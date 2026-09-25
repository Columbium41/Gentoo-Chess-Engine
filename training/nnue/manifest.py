"""Prepare labeled Phase 6 positions for deterministic NNUE training."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterator, Sequence

from .dataset import (
    DATASET_FEATURE_LAYOUT_ID,
    DATASET_HEADER_SIZE,
    DATASET_MAGIC,
    DATASET_RECORD_SIZE,
    DATASET_VERSION,
    PositionRecord,
    write_dataset,
)
from .sample_positions import zobrist_key


MANIFEST_VERSION = 1
DEFAULT_VALIDATION_FRACTION = 0.2
_UINT32_MAX = (1 << 32) - 1
_UINT64_MAX = (1 << 64) - 1


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_json(value: object) -> bytes:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")


def _sha256_json(value: object) -> str:
    return hashlib.sha256(_canonical_json(value)).hexdigest()


def _integer(value: object, name: str, minimum: int, maximum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer")
    if not minimum <= value <= maximum:
        raise ValueError(f"{name} must be in [{minimum}, {maximum}]")
    return value


def _positive_float(value: object, name: str) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a finite positive number") from error
    if not math.isfinite(parsed) or parsed <= 0.0:
        raise ValueError(f"{name} must be a finite positive number")
    return parsed


def _validate_fraction(value: float) -> float:
    try:
        fraction = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError("validation_fraction must be finite in [0, 1)") from error
    if not math.isfinite(fraction) or not 0.0 <= fraction < 1.0:
        raise ValueError("validation_fraction must be finite in [0, 1)")
    return fraction


def _game_ids_hash(game_ids: Sequence[str]) -> str:
    return hashlib.sha256(("\n".join(sorted(game_ids)) + "\n").encode()).hexdigest()


def _load_json(path: Path) -> dict[str, object]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ValueError(f"invalid provenance JSON: {path}") from error
    if not isinstance(value, dict):
        raise ValueError("provenance manifest must contain a JSON object")
    return value


def _provenance_contract(
    provenance: dict[str, object],
) -> tuple[dict[str, object], dict[str, object]]:
    teacher = provenance.get("teacher")
    if not isinstance(teacher, dict):
        raise ValueError("provenance manifest is missing teacher metadata")
    identity = teacher.get("identity")
    if not isinstance(identity, dict) or not identity:
        raise ValueError("provenance manifest is missing teacher identity")

    contract = provenance.get("score_contract")
    if not isinstance(contract, dict):
        contract = teacher.get("score_contract")
    if not isinstance(contract, dict):
        raise ValueError("provenance manifest is missing score contract")
    if contract.get("perspective") != "side_to_move":
        raise ValueError("score contract perspective must be side_to_move")
    if contract.get("target_units") != "normalized_evaluator_units":
        raise ValueError(
            "score contract target_units must be normalized_evaluator_units"
        )
    target_scale = _positive_float(contract.get("target_scale"), "target_scale")
    normalized_contract = dict(contract)
    normalized_contract["target_scale"] = target_scale
    return teacher, normalized_contract


def _provenance_output_hash(provenance: dict[str, object]) -> str:
    value = provenance.get("output_sha256")
    if value is None:
        outputs = provenance.get("outputs")
        if isinstance(outputs, dict):
            positions = outputs.get("positions")
            if isinstance(positions, dict):
                value = positions.get("sha256")
    if not isinstance(value, str) or not value:
        raise ValueError("provenance manifest is missing labeled output checksum")
    return value


def _provenance_record_count(provenance: dict[str, object]) -> int:
    value = provenance.get("record_count")
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError("provenance manifest has an invalid record count")
    return value


def _piece_bytes(board) -> bytes:
    values = bytearray(64)
    for square, piece in board.piece_map().items():
        values[square] = piece.piece_type + (0 if piece.color else 6)
    return bytes(values)


def _castling_rights(board) -> int:
    import chess

    rights = 0
    if board.has_kingside_castling_rights(chess.WHITE):
        rights |= 1
    if board.has_queenside_castling_rights(chess.WHITE):
        rights |= 2
    if board.has_kingside_castling_rights(chess.BLACK):
        rights |= 4
    if board.has_queenside_castling_rights(chess.BLACK):
        rights |= 8
    return rights


def _validated_record(
    value: object, line_number: int, target_scale: float
) -> tuple[dict[str, object], PositionRecord]:
    if not isinstance(value, dict):
        raise ValueError(f"line {line_number}: record must be a JSON object")

    game_id = value.get("game_id")
    if not isinstance(game_id, str) or not game_id:
        raise ValueError(f"line {line_number}: game_id is required")
    fen = value.get("fen")
    if not isinstance(fen, str) or not fen.strip():
        raise ValueError(f"line {line_number}: fen is required")

    try:
        import chess

        board = chess.Board(fen)
    except (ModuleNotFoundError, ValueError) as error:
        raise ValueError(f"line {line_number}: invalid FEN") from error
    if not board.is_valid():
        raise ValueError(f"line {line_number}: invalid FEN")

    zobrist = _integer(value.get("zobrist"), "zobrist", 0, _UINT64_MAX)
    if zobrist_key(board) != zobrist:
        raise ValueError(f"line {line_number}: Zobrist key does not match FEN")
    source = _integer(value.get("source"), "source", 0, 255)
    ply = _integer(value.get("ply"), "ply", 0, _UINT32_MAX)
    phase = value.get("phase")
    if not isinstance(phase, str) or not phase:
        raise ValueError(f"line {line_number}: phase is required")

    try:
        target = float(value.get("target"))
    except (TypeError, ValueError) as error:
        raise ValueError(f"line {line_number}: target is invalid") from error
    if not math.isfinite(target) or not -1.0 <= target <= 1.0:
        raise ValueError(f"line {line_number}: target must be in [-1, 1]")
    record_scale = _positive_float(value.get("target_scale"), "target_scale")
    if not math.isclose(record_scale, target_scale, rel_tol=1.0e-9, abs_tol=1.0e-12):
        raise ValueError(f"line {line_number}: target scale mismatch")

    position = PositionRecord(
        zobrist=zobrist,
        board=_piece_bytes(board),
        side_to_move=1 if board.turn else 0,
        castling_rights=_castling_rights(board),
        en_passant_square=board.ep_square if board.ep_square is not None else -1,
        ply=ply,
        target=target,
        source=source,
    )
    return {
        "game_id": game_id,
        "phase": phase,
        "source": source,
    }, position


def _iter_records(path: Path, target_scale: float) -> Iterator[tuple[dict[str, object], PositionRecord]]:
    try:
        handle = path.open("rb")
    except OSError:
        raise
    with handle:
        for line_number, raw_line in enumerate(handle, 1):
            if not raw_line.strip():
                continue
            try:
                value = json.loads(raw_line.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as error:
                raise ValueError(f"line {line_number}: invalid JSONL record") from error
            yield _validated_record(value, line_number, target_scale)


def _temporary_path(path: Path) -> Path:
    descriptor, name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    os.close(descriptor)
    return Path(name)


def prepare_dataset(
    labeled_positions: Path,
    provenance: Path,
    train_output: Path,
    validation_output: Path,
    manifest_output: Path,
    *,
    validation_fraction: float = DEFAULT_VALIDATION_FRACTION,
    seed: int = 0,
) -> dict[str, object]:
    """Publish deterministic binary train/validation datasets and metadata."""
    labeled_positions = Path(labeled_positions)
    provenance = Path(provenance)
    train_output = Path(train_output)
    validation_output = Path(validation_output)
    manifest_output = Path(manifest_output)
    if len({train_output, validation_output, manifest_output}) != 3:
        raise ValueError("train, validation, and manifest paths must differ")
    validation_fraction = _validate_fraction(validation_fraction)
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError("seed must be an integer")

    provenance_payload = _load_json(provenance)
    teacher, contract = _provenance_contract(provenance_payload)
    target_scale = float(contract["target_scale"])
    input_digest = _sha256(labeled_positions)
    if input_digest != _provenance_output_hash(provenance_payload):
        raise ValueError("provenance checksum mismatch")
    expected_count = _provenance_record_count(provenance_payload)

    groups: dict[str, int] = defaultdict(int)
    sources: Counter[str] = Counter()
    phases: Counter[str] = Counter()
    seen: set[int] = set()
    record_count = 0
    for metadata, position in _iter_records(labeled_positions, target_scale):
        if position.zobrist in seen:
            raise ValueError(f"duplicate Zobrist key: {position.zobrist}")
        seen.add(position.zobrist)
        groups[str(metadata["game_id"])] += 1
        sources[str(metadata["source"])] += 1
        phases[str(metadata["phase"])] += 1
        record_count += 1
    if record_count == 0:
        raise ValueError("labeled positions contain no records")
    if record_count != expected_count:
        raise ValueError("provenance record count mismatch")
    if validation_fraction > 0.0 and len(groups) < 2:
        raise ValueError("validation split requires at least two game IDs")

    game_ids = sorted(groups)
    shuffled = list(game_ids)
    random.Random(seed).shuffle(shuffled)
    validation_count = (
        max(1, math.ceil(len(shuffled) * validation_fraction))
        if validation_fraction > 0.0
        else 0
    )
    validation_ids = set(shuffled[:validation_count])
    train_ids = set(game_ids) - validation_ids
    if not train_ids or (validation_fraction > 0.0 and not validation_ids):
        raise ValueError("split must contain both train and validation game IDs")

    config = {
        "feature_layout_id": DATASET_FEATURE_LAYOUT_ID,
        "group_key": "game_id",
        "seed": seed,
        "validation_fraction": validation_fraction,
        "input_sha256": input_digest,
        "provenance_sha256": _sha256(provenance),
        "schema_version": DATASET_VERSION,
    }

    for path in (train_output, validation_output, manifest_output):
        path.parent.mkdir(parents=True, exist_ok=True)
    temporary_paths: list[Path] = []
    try:
        temporary_train = _temporary_path(train_output)
        temporary_validation = _temporary_path(validation_output)
        temporary_manifest = _temporary_path(manifest_output)
        temporary_paths.extend((temporary_train, temporary_validation, temporary_manifest))

        def records_for(wanted: set[str]) -> Iterator[PositionRecord]:
            for metadata, position in _iter_records(labeled_positions, target_scale):
                if str(metadata["game_id"]) in wanted:
                    yield position

        train_count = write_dataset(temporary_train, records_for(train_ids))
        validation_count = write_dataset(
            temporary_validation, records_for(validation_ids)
        )
        if _sha256(labeled_positions) != input_digest:
            raise ValueError("labeled positions changed during handoff")

        output_payload: dict[str, object] = {
            "manifest_version": MANIFEST_VERSION,
            "kind": "nnue-training-dataset",
            "record_count": record_count,
            "feature_layout_id": DATASET_FEATURE_LAYOUT_ID,
            "schema": {
                "magic": DATASET_MAGIC.decode("ascii"),
                "version": DATASET_VERSION,
                "header_size": DATASET_HEADER_SIZE,
                "record_size": DATASET_RECORD_SIZE,
            },
            "score_contract": contract,
            "teacher": teacher,
            "inputs": {
                "labeled_positions": {
                    "path": str(labeled_positions),
                    "sha256": input_digest,
                    "record_count": record_count,
                },
                "provenance": {
                    "path": str(provenance),
                    "sha256": _sha256(provenance),
                },
            },
            "split": {
                "group_key": "game_id",
                "seed": seed,
                "validation_fraction": validation_fraction,
                "group_count": len(game_ids),
                "train_group_count": len(train_ids),
                "validation_group_count": len(validation_ids),
                "train_game_ids_sha256": _game_ids_hash(sorted(train_ids)),
                "validation_game_ids_sha256": _game_ids_hash(sorted(validation_ids)),
            },
            "records": {
                "total": record_count,
                "train": train_count,
                "validation": validation_count,
                "sources": dict(sorted(sources.items())),
                "phases": dict(sorted(phases.items())),
            },
            "config": config,
            "config_sha256": _sha256_json(config),
            "outputs": {
                "train": {
                    "path": str(train_output),
                    "sha256": _sha256(temporary_train),
                    "record_count": train_count,
                },
                "validation": {
                    "path": str(validation_output),
                    "sha256": _sha256(temporary_validation),
                    "record_count": validation_count,
                },
            },
        }
        temporary_manifest.write_text(
            json.dumps(output_payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary_train, train_output)
        temporary_paths.remove(temporary_train)
        os.replace(temporary_validation, validation_output)
        temporary_paths.remove(temporary_validation)
        os.replace(temporary_manifest, manifest_output)
        temporary_paths.remove(temporary_manifest)
        return output_payload
    finally:
        for path in temporary_paths:
            path.unlink(missing_ok=True)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labeled_positions", type=Path)
    parser.add_argument("provenance", type=Path)
    parser.add_argument("train", type=Path)
    parser.add_argument("validation", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument(
        "--validation-fraction",
        type=float,
        default=DEFAULT_VALIDATION_FRACTION,
    )
    parser.add_argument("--seed", type=int, default=0)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        payload = prepare_dataset(
            args.labeled_positions,
            args.provenance,
            args.train,
            args.validation,
            args.manifest,
            validation_fraction=args.validation_fraction,
            seed=args.seed,
        )
    except (OSError, ValueError) as error:
        print(f"dataset handoff failed: {error}", file=sys.stderr)
        return 1
    print(
        f"dataset handoff: {args.train} ({payload['records']['train']} records), "
        f"{args.validation} ({payload['records']['validation']} records), "
        f"manifest {args.manifest}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["DEFAULT_VALIDATION_FRACTION", "MANIFEST_VERSION", "main", "prepare_dataset"]
