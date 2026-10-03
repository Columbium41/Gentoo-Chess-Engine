"""Verified terminal-position mask sidecars for prepared NND datasets.

The 84-byte NND record has no halfmove clock, game history, or terminal flag,
so terminal status cannot be recovered from reconstructed NND boards or from
a zero target. This module derives it from the original labeled FENs (which
keep their clocks) and, where repetition could matter, from a legal replay of
the source game. The result is a sidecar bound to the dataset manifest, split
membership, labeled source, NND files, and per-row Zobrist sequence; the NND
and network v1 formats are unchanged.

Status precedence per row: ``checkmate`` > ``automatic_draw`` (stalemate,
insufficient material, seventy-five-move rule, fivefold repetition) >
``claimable_draw`` (fifty-move claim, threefold repetition) >
``history_unknown`` > ``nonterminal``. Only ``nonterminal`` rows are eligible
for an auxiliary material term. Teacher mate scores on non-checkmate boards
are recorded but retained, and a zero target never implies a terminal draw.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import tempfile
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import chess

from .dataset import DATASET_HEADER_SIZE, DATASET_RECORD_SIZE, read_dataset
from .manifest import _load_json, _resolve_manifest_path, _sha256, verify_split_membership
from .sample_positions import zobrist_key
from ..artifacts import publish_artifacts, validate_artifact_paths
from ..import_pgn import iter_games
from ..run_record import build_run_record


MASK_KIND = "nnue-terminal-mask"
MASK_VERSION = 1
SPLITS = ("train", "validation")
# A threefold claim needs the claimed position at plies t-8, t-4, t (or, when
# claimed by announcing a move, t-3, t-7, t+1), all after the last capture or
# pawn move; with fewer reversible plies no repetition claim is possible.
REPETITION_HISTORY_MIN_HALFMOVES = 7
MISSING_HISTORY_POLICIES = ("exclude", "fail")
HISTORY_STATES = ("verified", "partial", "not_required", "unknown")
AUTOMATIC_REASONS = ("stalemate", "insufficient_material", "seventyfive_move", "fivefold_repetition")
CLAIMABLE_REASONS = ("fifty_move_claim", "fifty_move_claim_by_move", "threefold_repetition_claim",
                     "threefold_repetition_claim_by_move")
STATUSES = ("checkmate", "automatic_draw", "claimable_draw", "history_unknown", "nonterminal")


def mask_policy(missing_history: str = "exclude") -> dict[str, object]:
    if missing_history not in MISSING_HISTORY_POLICIES:
        raise ValueError(f"missing_history must be one of {MISSING_HISTORY_POLICIES}")
    return {
        "eligible_status": "nonterminal",
        "status_precedence": list(STATUSES),
        "checkmate": "exclude",
        "automatic_draws": {"reasons": list(AUTOMATIC_REASONS), "treatment": "exclude"},
        "claimable_draws": {
            "reasons": list(CLAIMABLE_REASONS), "treatment": "exclude",
            "fifty_move_claim": "labeled FEN halfmove clock >= 100 and not checkmate",
            "fifty_move_claim_by_move": "a legal move reaches halfmove clock 100 (python-chess can_claim_fifty_moves)",
            "threefold_repetition_claim": "current position occurred >= 3 times in replayed history",
            "threefold_repetition_claim_by_move": "a legal move repeats a position a third time "
                                                  "(python-chess can_claim_threefold_repetition)",
        },
        "insufficient_material": "python-chess is_insufficient_material on the labeled FEN (automatic draw)",
        "seventyfive_move": "labeled FEN halfmove clock >= 150 and not checkmate (automatic draw)",
        "nonterminal_mate_score": "retain_and_count; teacher mate scores on non-checkmate boards are eligible",
        "zero_target": "never_infer_terminal_status",
        "history_source": "replay the source-PGN mainline to the record ply; require exact FEN equality "
                          "and one consistent classification across duplicate game identities",
        "history_required_when": f"labeled FEN halfmove clock >= {REPETITION_HISTORY_MIN_HALFMOVES}",
        "history_states": {
            "not_required": "repetition impossible from the FEN halfmove clock; FEN-only checks",
            "verified": "replayed history covers every reversible ply since the last capture/pawn move",
            "partial": "replay starts from a custom FEN inside the reversible window; repetitions "
                       "found are used, otherwise status is history_unknown",
            "unknown": "no matching replay (missing game, FEN mismatch, or ambiguous duplicates)",
        },
        "missing_history": missing_history,
        "missing_history_treatment": ("exclude as history_unknown" if missing_history == "exclude"
                                      else "abort mask construction"),
    }


def classify_board(board: chess.Board, *, history: str) -> tuple[str, list[str]]:
    """Classify a board; ``history`` is one of ``HISTORY_STATES``.

    For ``verified`` or ``partial`` history, ``board`` must carry the replayed
    move stack. Draw status never depends on the label or material balance.
    """
    if history not in HISTORY_STATES:
        raise ValueError(f"unsupported history state: {history}")
    if board.is_checkmate():
        return "checkmate", ["checkmate"]
    replayed = history in {"verified", "partial"}
    reasons = []
    if board.is_stalemate():
        reasons.append("stalemate")
    if board.is_insufficient_material():
        reasons.append("insufficient_material")
    if board.is_seventyfive_moves():
        reasons.append("seventyfive_move")
    if replayed and board.is_fivefold_repetition():
        reasons.append("fivefold_repetition")
    if board.is_fifty_moves():
        reasons.append("fifty_move_claim")
    elif board.can_claim_fifty_moves():
        reasons.append("fifty_move_claim_by_move")
    if replayed and board.is_repetition(3):
        reasons.append("threefold_repetition_claim")
    elif replayed and board.can_claim_threefold_repetition():
        reasons.append("threefold_repetition_claim_by_move")
    if any(reason in AUTOMATIC_REASONS for reason in reasons):
        return "automatic_draw", reasons
    if reasons:
        return "claimable_draw", reasons
    if history in {"partial", "unknown"}:
        return "history_unknown", ["history_unknown"]
    return "nonterminal", []


def replay_history_state(board: chess.Board) -> str:
    """Return verified or partial for a board replayed from its game start."""
    return "verified" if board.halfmove_clock <= len(board.move_stack) else "partial"


def _zobrist_sequence_sha256(keys: Iterable[int]) -> str:
    digest = hashlib.sha256()
    for key in keys:
        digest.update(struct.pack("<Q", key))
    return digest.hexdigest()


def _nnd_zobrists(path: Path) -> list[int]:
    """Read the per-row Zobrist keys of a well-formed NND file in row order."""
    data = Path(path).read_bytes()
    if len(data) < DATASET_HEADER_SIZE:
        raise ValueError("truncated dataset header")
    magic, version, _layout, record_size, count = struct.unpack_from("<4sHHIQ", data)
    if magic != b"NND1" or version != 1 or record_size != DATASET_RECORD_SIZE:
        raise ValueError("unsupported NND dataset")
    if len(data) != DATASET_HEADER_SIZE + count * DATASET_RECORD_SIZE:
        raise ValueError("NND size does not match its record count")
    return [struct.unpack_from("<Q", data, DATASET_HEADER_SIZE + row * DATASET_RECORD_SIZE)[0]
            for row in range(count)]


def _load_labels(path: Path) -> dict[int, dict]:
    rows: dict[int, dict] = {}
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            key = int(value["zobrist"])
            if key in rows:
                raise ValueError(f"line {line_number}: duplicate labeled Zobrist key {key}")
            board = chess.Board(value["fen"])
            if zobrist_key(board) != key:
                raise ValueError(f"line {line_number}: labeled FEN does not match its Zobrist key")
            rows[key] = value
    return rows


def _replay_histories(labels: dict[int, dict], keys: Iterable[int], pgns: Sequence[Path]):
    """Replay source games; return matching boards (with move stacks) per requested key."""
    wanted: dict[str, dict[int, list[int]]] = defaultdict(lambda: defaultdict(list))
    for key in keys:
        row = labels[key]
        if isinstance(row.get("game_id"), str) and isinstance(row.get("ply"), int):
            wanted[row["game_id"]][row["ply"]].append(key)
    matches: dict[int, list[chess.Board]] = defaultdict(list)
    games_seen = Counter()
    pgn_info = []
    for pgn in pgns:
        count = 0
        for game in iter_games(Path(pgn)):
            count += 1
            games_seen[game.game_id] += 1
            plies = wanted.get(game.game_id)
            if not plies:
                continue
            board = chess.Board(game.initial_fen)
            for ply in range(0, max(plies) + 1):
                if ply > 0:
                    if ply > len(game.moves):
                        break
                    board.push(chess.Move.from_uci(game.moves[ply - 1]))
                for key in plies.get(ply, ()):
                    if board.fen(en_passant="fen") == labels[key]["fen"]:
                        matches[key].append(board.copy(stack=True))
        pgn_info.append({"path": str(Path(pgn).resolve()), "sha256": _sha256(Path(pgn)),
                         "game_count": count})
    return matches, games_seen, pgn_info


def _row_entry(row: int, key: int, label: dict, status: str, reasons: list[str], history: str):
    return {"row": row, "zobrist": key, "game_id": label.get("game_id"), "ply": label.get("ply"),
            "fen_sha256": hashlib.sha256(label["fen"].encode("utf-8")).hexdigest(),
            "status": status, "reasons": reasons, "history": history}


def build_terminal_mask(dataset_manifest: Path, source_pgns: Sequence[Path], *,
                        missing_history: str = "exclude") -> dict[str, object]:
    """Build the sidecar payload for a prepared dataset manifest."""
    policy = mask_policy(missing_history)
    dataset_manifest = Path(dataset_manifest)
    manifest = _load_json(dataset_manifest)
    proof = verify_split_membership(
        _resolve_manifest_path(dataset_manifest, manifest["outputs"]["train"]["path"]),
        _resolve_manifest_path(dataset_manifest, manifest["outputs"]["validation"]["path"]),
        dataset_manifest)
    labels_ref = manifest["inputs"]["labeled_positions"]
    labels_path = _resolve_manifest_path(dataset_manifest, labels_ref["path"])
    if _sha256(labels_path) != labels_ref["sha256"]:
        raise ValueError("labeled positions do not match the dataset manifest")
    labels = _load_labels(labels_path)

    split_keys: dict[str, list[int]] = {}
    nnd_refs: dict[str, dict] = {}
    for split in SPLITS:
        ref = manifest["outputs"][split]
        path = _resolve_manifest_path(dataset_manifest, ref["path"])
        digest = _sha256(path)
        if digest != ref["sha256"]:
            raise ValueError(f"{split} NND does not match the dataset manifest")
        keys = [record.zobrist for record in read_dataset(path)]
        if len(keys) != ref["record_count"]:
            raise ValueError(f"{split} NND record count does not match the dataset manifest")
        missing = [key for key in keys if key not in labels]
        if missing:
            raise ValueError(f"{split} NND key {missing[0]} is absent from the labeled source")
        split_keys[split] = keys
        nnd_refs[split] = {"path": str(path.resolve()), "sha256": digest, "record_count": len(keys)}

    needs_history = [key for keys in split_keys.values() for key in keys
                     if chess.Board(labels[key]["fen"]).halfmove_clock >= REPETITION_HISTORY_MIN_HALFMOVES]
    matches, games_seen, pgn_info = _replay_histories(labels, needs_history, source_pgns)
    needs = set(needs_history)

    splits: dict[str, object] = {}
    totals: Counter = Counter()
    for split in SPLITS:
        counts: Counter = Counter()
        excluded, mate_rows = [], []
        eligible = 0
        for row, key in enumerate(split_keys[split]):
            label = labels[key]
            if key not in needs:
                board, history = chess.Board(label["fen"]), "not_required"
            else:
                candidates = matches.get(key, [])
                outcomes = set()
                for candidate in candidates:
                    state = replay_history_state(candidate)
                    status, reasons = classify_board(candidate, history=state)
                    outcomes.add((state, status, tuple(reasons)))
                if len(outcomes) == 1:
                    board = candidates[0]
                    history = replay_history_state(board)
                else:
                    board, history = chess.Board(label["fen"]), "unknown"
                    counts["history_ambiguous" if outcomes else
                           ("history_game_missing" if games_seen[label.get("game_id")] == 0
                            else "history_replay_mismatch")] += 1
            status, reasons = classify_board(board, history=history)
            if status == "history_unknown" and missing_history == "fail":
                raise ValueError(f"{split} row {row} (Zobrist {key}) needs unavailable game history")
            counts[f"history_{history}"] += 1
            counts[f"status_{status}"] += 1
            for reason in reasons:
                counts[f"reason_{reason}"] += 1
            score = label.get("teacher_score")
            is_mate_score = isinstance(score, dict) and score.get("kind") == "mate"
            if is_mate_score and status != "checkmate":
                counts["nonterminal_mate_score"] += 1
                mate_rows.append(row)
            if status != "nonterminal" and float(label.get("target", 0.0)) == 0.0:
                counts["excluded_zero_target"] += 1
            if status == "nonterminal" and float(label.get("target", 0.0)) == 0.0:
                counts["eligible_zero_target"] += 1
            if status == "nonterminal":
                eligible += 1
            else:
                excluded.append(_row_entry(row, key, label, status, reasons, history))
        totals.update(counts)
        splits[split] = {
            "nnd": nnd_refs[split],
            "zobrist_sequence_sha256": _zobrist_sequence_sha256(split_keys[split]),
            "records": len(split_keys[split]), "eligible_records": eligible,
            "excluded_records": len(excluded), "counts": dict(sorted(counts.items())),
            "excluded_rows": excluded, "nonterminal_mate_score_rows": mate_rows,
        }
    membership = manifest.get("split_membership") or {}
    payload = {
        "kind": MASK_KIND, "mask_version": MASK_VERSION, "policy": policy,
        "inputs": {
            "dataset_manifest": {"path": str(dataset_manifest.resolve()),
                                 "sha256": _sha256(dataset_manifest)},
            "split_membership": ({"path": str(_resolve_manifest_path(dataset_manifest, membership["path"]).resolve()),
                                  "sha256": membership.get("sha256")} if membership else None),
            "labeled_positions": {"path": str(labels_path.resolve()), "sha256": labels_ref["sha256"],
                                  "record_count": len(labels)},
            "provenance": manifest["inputs"].get("provenance"),
            "source_pgns": pgn_info,
        },
        "split_membership_proof": proof,
        "records": {"total": sum(len(keys) for keys in split_keys.values()),
                    "history_required": len(needs),
                    "eligible": sum(s["eligible_records"] for s in splits.values()),
                    "excluded": sum(s["excluded_records"] for s in splits.values()),
                    "counts": dict(sorted(totals.items()))},
        "splits": splits,
    }
    return payload


def write_terminal_mask(dataset_manifest: Path, source_pgns: Sequence[Path], output: Path, *,
                        missing_history: str = "exclude", invocation=None) -> dict[str, object]:
    output = Path(output)
    if output.exists():
        raise ValueError(f"refusing to overwrite existing artifact: {output}")
    manifest = _load_json(Path(dataset_manifest))
    inputs = [Path(dataset_manifest), *map(Path, source_pgns)]
    inputs += [_resolve_manifest_path(Path(dataset_manifest), manifest["outputs"][s]["path"]) for s in SPLITS]
    validate_artifact_paths(inputs, [output])
    payload = build_terminal_mask(dataset_manifest, source_pgns, missing_history=missing_history)
    root = Path(__file__).resolve().parents[2]
    payload["run_record"] = build_run_record(
        tool="nnue-terminal-mask-v1", config={"missing_history": missing_history,
                                              "mask_version": MASK_VERSION},
        invocation=invocation, input_paths={f"input_{i}": p for i, p in enumerate(inputs)},
        code_paths=[root / "training/nnue/terminal_mask.py", root / "training/nnue/dataset.py",
                    root / "training/nnue/manifest.py", root / "training/import_pgn.py"])
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{output.name}.", suffix=".tmp", dir=output.parent)
    os.close(fd)
    staged = Path(name)
    try:
        staged.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        publish_artifacts([(staged, output)])
    finally:
        staged.unlink(missing_ok=True)
    return payload


@dataclass(frozen=True)
class TerminalMask:
    """Row-indexed eligibility for one verified NND split."""

    split: str
    nnd_sha256: str
    zobrists: tuple[int, ...]
    eligible: tuple[bool, ...]
    excluded: dict[int, dict]

    def __len__(self) -> int:
        return len(self.eligible)

    def is_eligible(self, row: int, zobrist: int | None = None) -> bool:
        if zobrist is not None and self.zobrists[row] != zobrist:
            raise ValueError(f"row {row} Zobrist {zobrist} does not match the masked dataset")
        return self.eligible[row]

    def eligibility(self, rows: Iterable[int], zobrists: Iterable[int] | None = None) -> list[bool]:
        rows = list(rows)
        keys = [None] * len(rows) if zobrists is None else list(zobrists)
        if len(keys) != len(rows):
            raise ValueError("rows and zobrists must have equal length")
        return [self.is_eligible(row, key) for row, key in zip(rows, keys)]


def load_terminal_mask(sidecar: Path, split: str, nnd_path: Path, *,
                       dataset_manifest: Path | None = None) -> TerminalMask:
    """Load one split's mask after verifying the sidecar binds ``nnd_path``."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}")
    payload = json.loads(Path(sidecar).read_text(encoding="utf-8"))
    if payload.get("kind") != MASK_KIND or payload.get("mask_version") != MASK_VERSION:
        raise ValueError("unsupported terminal mask sidecar")
    if dataset_manifest is not None and \
            _sha256(Path(dataset_manifest)) != payload["inputs"]["dataset_manifest"]["sha256"]:
        raise ValueError("terminal mask was built for a different dataset manifest")
    entry = payload["splits"][split]
    digest = _sha256(Path(nnd_path))
    if digest != entry["nnd"]["sha256"]:
        raise ValueError(f"terminal mask {split} NND checksum mismatch")
    keys = _nnd_zobrists(Path(nnd_path))
    if len(keys) != entry["records"] or \
            _zobrist_sequence_sha256(keys) != entry["zobrist_sequence_sha256"]:
        raise ValueError(f"terminal mask {split} row identity mismatch")
    eligible = [True] * len(keys)
    excluded = {}
    for item in entry["excluded_rows"]:
        row = item["row"]
        if not 0 <= row < len(keys) or keys[row] != item["zobrist"] or row in excluded:
            raise ValueError(f"terminal mask {split} excluded row {row} identity mismatch")
        eligible[row] = False
        excluded[row] = item
    if sum(eligible) != entry["eligible_records"]:
        raise ValueError(f"terminal mask {split} eligible count mismatch")
    return TerminalMask(split, digest, tuple(keys), tuple(eligible), excluded)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset-manifest", type=Path, required=True)
    parser.add_argument("--source-pgn", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--missing-history", choices=MISSING_HISTORY_POLICIES, default="exclude")
    args = parser.parse_args(argv)
    payload = write_terminal_mask(args.dataset_manifest, args.source_pgn, args.output,
                                  missing_history=args.missing_history,
                                  invocation=sys.argv if argv is None else ["terminal_mask", *argv])
    json.dump({"output": str(args.output), "records": payload["records"]}, sys.stdout, indent=2,
              sort_keys=True)
    sys.stdout.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["MASK_KIND", "MASK_VERSION", "TerminalMask", "build_terminal_mask", "classify_board",
           "load_terminal_mask", "mask_policy", "write_terminal_mask"]
