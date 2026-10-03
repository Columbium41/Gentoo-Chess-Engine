"""Generate deterministic, unlabeled short continuations from positions."""

from __future__ import annotations

import argparse
import json
import operator
import random
import sys
from pathlib import Path
from typing import Iterable, Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.nnue.sample_positions import (  # noqa: E402
    _phase,
    PLY_CONVENTION,
    SAMPLE_POLICY_VERSION,
    _sha256,
    game_ply_of,
    zobrist_key,
)
from training.selfplay import _publish_files, _temporary_path  # noqa: E402
from training.artifacts import validate_artifact_paths  # noqa: E402
from training.run_record import build_run_record  # noqa: E402


MANIFEST_VERSION = 1
CONTINUATION_SOURCE = 3
_UINT64_MAX = (1 << 64) - 1
_CAPTURE_VALUES = {1: 100, 2: 320, 3: 330, 4: 500, 5: 900, 6: 0}


def _augmentation_code_paths() -> tuple[Path, ...]:
    root = Path(__file__).resolve().parents[1]
    return tuple(root / relative for relative in (
        "training/augment_positions.py", "training/selfplay.py",
        "training/nnue/sample_positions.py", "training/artifacts.py",
        "training/run_record.py",
    ))


def _integer(
    value: object,
    name: str,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    try:
        value = operator.index(value)
    except TypeError as error:
        raise ValueError(f"{name} must be an integer") from error
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be at least {minimum}")
    if maximum is not None and value > maximum:
        if minimum is not None:
            raise ValueError(f"{name} must be in [{minimum}, {maximum}]")
        raise ValueError(f"{name} must be at most {maximum}")
    return value


def _validated_record(
    value: object, line_number: int
) -> tuple[dict, object, int, str, int]:
    if not isinstance(value, dict):
        raise ValueError(f"line {line_number}: record must be a JSON object")
    game_id = value.get("game_id")
    if not isinstance(game_id, str) or not game_id.strip():
        raise ValueError(f"line {line_number}: game_id is required")
    fen = value.get("fen")
    if not isinstance(fen, str) or not fen.strip():
        raise ValueError(f"line {line_number}: fen is required")
    try:
        import chess

        board = chess.Board(fen)
    except ValueError as error:
        raise ValueError(f"line {line_number}: invalid FEN") from error
    if not board.is_valid():
        raise ValueError(f"line {line_number}: invalid FEN")
    ply = _integer(value.get("ply"), "ply", 0)
    key = _integer(value.get("zobrist"), "zobrist", 0, _UINT64_MAX)
    if zobrist_key(board) != key:
        raise ValueError(f"line {line_number}: Zobrist key does not match FEN")
    return value, board, ply, game_id, key


def _read_positions(path: Path) -> list[tuple[dict, object, int, str, int]]:
    records = []
    with path.open("rb") as source:
        for line_number, raw_line in enumerate(source, 1):
            if not raw_line.strip():
                continue
            try:
                value = json.loads(raw_line.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as error:
                raise ValueError(f"invalid JSONL at line {line_number}") from error
            records.append(_validated_record(value, line_number))
    return records


def _legal_moves(board):
    return sorted(board.legal_moves, key=lambda move: move.uci())


def _victim_value(board, move, chess) -> int:
    victim = board.piece_at(move.to_square)
    return _CAPTURE_VALUES[chess.PAWN if victim is None else victim.piece_type]


def _best_capture(board, captures, chooser, chess):
    best = max(_victim_value(board, move, chess) for move in captures)
    tied = [move for move in captures if _victim_value(board, move, chess) == best]
    return chooser.choice(tied)


def augment_records(
    records: Iterable[dict],
    *,
    seed: int = 55,
    max_parents: int = 8192,
    excluded_keys: Iterable[int] = (),
) -> list[dict[str, object]]:
    """Return deterministic, unlabeled positions from short legal continuations."""
    seed = _integer(seed, "seed")
    max_parents = _integer(max_parents, "max_parents", 1)
    parents = [
        _validated_record(record, index)
        for index, record in enumerate(records, 1)
    ]
    excluded = {
        _integer(key, "excluded key", 0, _UINT64_MAX) for key in excluded_keys
    }
    input_keys = {key for _record, _board, _ply, _game_id, key in parents}
    seen = input_keys | excluded
    parents.sort(key=lambda item: (item[3], item[2], item[4]))
    chooser = random.Random(seed)
    if len(parents) > max_parents:
        parents = chooser.sample(parents, max_parents)

    import chess

    descendants: list[dict[str, object]] = []

    def emit(parent, board, ply: int, moves: list[str]) -> None:
        key = zobrist_key(board)
        if key in seen:
            return
        seen.add(key)
        root, _root_board, _root_ply, game_id, root_key = parent
        game_ply = game_ply_of(board)
        descendants.append(
            {
                "game_id": game_id,
                "root_game_id": root.get("root_game_id", game_id),
                "opening_id": root.get("opening_id"),
                "opening_cluster_id": root.get("opening_cluster_id"),
                "parent_fen": root["fen"],
                "parent_zobrist": root_key,
                "moves": moves,
                "fen": board.fen(en_passant="fen"),
                "zobrist": key,
                "ply": ply,
                "root_ply_offset": game_ply - ply,
                "game_ply": game_ply,
                "phase": _phase(board, game_ply),
                "source": CONTINUATION_SOURCE,
            }
        )

    for parent in parents:
        root, board, root_ply, _game_id, _root_key = parent
        legal = _legal_moves(board)
        captures = [move for move in legal if board.is_capture(move)]
        quiets = [move for move in legal if not board.is_capture(move)]
        if captures:
            first_moves = [_best_capture(board, captures, chooser, chess)]
            if quiets:
                first_moves.append(chooser.choice(quiets))
        else:
            first_moves = chooser.sample(quiets, min(2, len(quiets)))

        for first_move in first_moves:
            child = board.copy(stack=True)
            child.push(first_move)
            moves = [first_move.uci()]
            emit(parent, child, root_ply + 1, moves)

            replies = _legal_moves(child)
            if not replies:
                continue
            reply_captures = [move for move in replies if child.is_capture(move)]
            reply = (
                _best_capture(child, reply_captures, chooser, chess)
                if reply_captures
                else chooser.choice(replies)
            )
            child.push(reply)
            emit(parent, child, root_ply + 2, moves + [reply.uci()])

    return descendants


def _paths(input_path: Path, output_path: Path, manifest_path: Path,
           exclusions: Sequence[Path]) -> None:
    validate_artifact_paths([input_path, *exclusions, *_augmentation_code_paths()],
                            [output_path, manifest_path])


def generate_augmentations(
    input_path: Path,
    output_path: Path,
    manifest_path: Path,
    *,
    seed: int = 55,
    max_parents: int = 8192,
    exclude_positions: Sequence[Path] = (),
    invocation: Sequence[str] | None = None,
    invocation_source: str = "reconstructed",
) -> dict[str, object]:
    """Generate JSONL descendants and their deterministic provenance manifest."""
    seed = _integer(seed, "seed")
    max_parents = _integer(max_parents, "max_parents", 1)
    input_path, output_path, manifest_path = map(Path, (input_path, output_path, manifest_path))
    if isinstance(exclude_positions, (str, Path)):
        exclusion_paths = [Path(exclude_positions)]
    else:
        exclusion_paths = [Path(path) for path in exclude_positions]
    _paths(input_path, output_path, manifest_path, exclusion_paths)
    if not input_path.is_file():
        raise FileNotFoundError(f"input positions file not found: {input_path}")
    for path in exclusion_paths:
        if not path.is_file():
            raise FileNotFoundError(f"excluded positions file not found: {path}")

    input_records = _read_positions(input_path)
    excluded_records = [
        record
        for path in exclusion_paths
        for record in _read_positions(path)
    ]
    descendants = augment_records(
        [record for record, _board, _ply, _game_id, _key in input_records],
        seed=seed,
        max_parents=max_parents,
        excluded_keys=(key for _record, _board, _ply, _game_id, key in excluded_records),
    )

    temporary_output = _temporary_path(output_path, ".tmp")
    temporary_manifest: Path | None = None
    try:
        with temporary_output.open("w", encoding="utf-8", newline="\n") as output:
            for record in descendants:
                output.write(json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n")
        manifest = {
            "manifest_version": MANIFEST_VERSION,
            "input_path": str(input_path),
            "input_sha256": _sha256(input_path),
            "exclusion_inputs": [
                {"path": str(path), "sha256": _sha256(path)}
                for path in exclusion_paths
            ],
            "output_path": str(output_path),
            "output_sha256": _sha256(temporary_output),
            "source": {"code": CONTINUATION_SOURCE, "name": "continuation"},
            "input_parent_count": len(input_records),
            "sampled_parent_count": min(len(input_records), max_parents),
            "descendant_count": len(descendants),
            "sample_policy": {
                "version": SAMPLE_POLICY_VERSION,
                "ply_convention": PLY_CONVENTION,
                "seed": seed,
                "max_parents": max_parents,
                "parent_order": ["game_id", "ply", "zobrist"],
                "root_branches": "highest-value capture plus one seeded quiet move; without captures, up to two distinct seeded quiet moves",
                "capture_ties": "sort by UCI, then choose with the seeded RNG",
                "capture_values": {
                    "pawn": 100,
                    "knight": 320,
                    "bishop": 330,
                    "rook": 500,
                    "queen": 900,
                },
                "reply": "highest-value capture, otherwise one seeded legal move",
                "max_branches_per_parent": 2,
                "max_plies_per_branch": 2,
                "deduplicate": "Zobrist keys from inputs, exclusions, and prior descendants; traverse excluded first-ply positions",
            },
            "run_record": build_run_record(
                tool="augment-positions-v1",
                seed=seed,
                config={"seed": seed, "max_parents": max_parents,
                        "exclusion_count": len(exclusion_paths),
                        "deterministic": True},
                invocation=tuple(invocation) if invocation is not None else (
                    "generate_augmentations", str(input_path), "--output", str(output_path),
                    "--manifest", str(manifest_path)),
                invocation_source=invocation_source,
                input_paths={
                    "positions": input_path,
                    **{f"excluded_{index}": path for index, path in enumerate(exclusion_paths)},
                },
                code_paths=_augmentation_code_paths(),
            ),
        }
        temporary_manifest = _temporary_path(manifest_path, ".tmp")
        temporary_manifest.write_text(
            json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        _publish_files(
            [(temporary_output, output_path), (temporary_manifest, manifest_path)]
        )
        temporary_output = None
        temporary_manifest = None
        return manifest
    finally:
        if temporary_output is not None:
            temporary_output.unlink(missing_ok=True)
        if temporary_manifest is not None:
            temporary_manifest.unlink(missing_ok=True)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=55)
    parser.add_argument("--max-parents", type=int, default=8192)
    parser.add_argument("--exclude-positions", type=Path, action="append", default=[])
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        manifest = generate_augmentations(
            args.input,
            args.output,
            args.manifest,
            seed=args.seed,
            max_parents=args.max_parents,
            exclude_positions=args.exclude_positions,
            invocation=tuple(sys.argv if argv is None else argv),
            invocation_source="captured",
        )
    except (OSError, ValueError) as error:
        print(f"augmentation failed: {error}", file=sys.stderr)
        return 1
    print(f"descendants: {manifest['descendant_count']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "CONTINUATION_SOURCE",
    "MANIFEST_VERSION",
    "augment_records",
    "build_parser",
    "generate_augmentations",
    "main",
]
