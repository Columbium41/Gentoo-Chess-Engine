"""Label sampled NNUE positions with a stronger UCI teacher."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import tempfile
from pathlib import Path
from typing import TextIO

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.teacher import (  # noqa: E402
    MATE_SCORE_CP,
    TARGET_TEMPERATURE_CP,
    TeacherError,
    TeacherScore,
    TEACHER_PARSER_VERSION,
    UciTeacher,
    _validate_depth,
    _validate_timeout,
    score_contract,
)
from training.artifacts import publish_artifacts, validate_artifact_paths  # noqa: E402


MANIFEST_VERSION = 1


def _validate_output_scale(output_scale: float) -> float:
    try:
        value = float(output_scale)
    except (TypeError, ValueError) as error:
        raise ValueError("output_scale must be a finite positive number") from error
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError("output_scale must be a finite positive number")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _temporary_file(path: Path, suffix: str) -> tuple[Path, TextIO]:
    handle = tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        newline="\n",
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=suffix,
        delete=False,
    )
    return Path(handle.name), handle


def _label_record(
    record: dict[str, object], result: TeacherScore, target_scale: float
) -> dict[str, object]:
    labeled = dict(record)
    labeled.update(
        {
            "teacher_score_cp": result.score_cp,
            "target": result.target,
            "target_scale": target_scale,
            "teacher_depth": result.depth,
            "teacher_score": {"kind": result.kind, "value": result.value},
        }
    )
    return labeled


def _teacher_manifest(identity: dict[str, object]) -> dict[str, object]:
    protocol_identity = {
        key: value
        for key, value in identity.items()
        if key in {"name", "author"}
    }
    return {
        "path": identity.get("path"),
        "resolved_path": identity.get("resolved_path"),
        "sha256": identity.get("sha256"),
        "identity": protocol_identity,
        "supported_options": identity.get("supported_options", []),
        "effective_options": identity.get("effective_options", {}),
    }


def label_positions(
    input_path: Path,
    output_path: Path,
    manifest_path: Path,
    engine_path: str,
    depth: int,
    timeout: float = 10.0,
    output_scale: float = 1.0,
    hash_mb: int = 16,
) -> int:
    """Label every non-empty JSONL input record and publish a manifest."""
    input_path = Path(input_path)
    output_path = Path(output_path)
    manifest_path = Path(manifest_path)
    validate_artifact_paths((input_path,), (output_path, manifest_path))
    depth = _validate_depth(depth)
    timeout = _validate_timeout(timeout)
    output_scale = _validate_output_scale(output_scale)
    if isinstance(hash_mb, bool) or not isinstance(hash_mb, int) or hash_mb < 1:
        raise ValueError("hash_mb must be a positive integer")
    if not input_path.is_file():
        raise FileNotFoundError(f"input positions file not found: {input_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    target_scale = 1.0 / output_scale
    temporary_output: Path | None = None
    temporary_manifest: Path | None = None
    count = 0

    try:
        temporary_output, output_handle = _temporary_file(output_path, ".tmp")
        with output_handle:
            input_digest = hashlib.sha256()
            with input_path.open("rb") as source, UciTeacher(
                engine_path, timeout=timeout, hash_mb=hash_mb
            ) as teacher:
                for line_number, raw_line in enumerate(source, 1):
                    input_digest.update(raw_line)
                    if not raw_line.strip():
                        continue
                    try:
                        line = raw_line.decode("utf-8")
                        record = json.loads(line)
                    except (UnicodeDecodeError, json.JSONDecodeError) as error:
                        raise ValueError(
                            f"invalid JSONL input at line {line_number}"
                        ) from error
                    if not isinstance(record, dict):
                        raise ValueError(
                            f"input line {line_number} must contain a JSON object"
                        )
                    fen = record.get("fen")
                    if not isinstance(fen, str) or not fen.strip():
                        raise ValueError(
                            f"input line {line_number} has no non-empty fen"
                        )
                    try:
                        result = teacher.score(fen, depth)
                    except TeacherError as error:
                        raise type(error)(
                            f"input line {line_number}: {error}"
                        ) from error
                    output_handle.write(
                        json.dumps(
                            _label_record(record, result, target_scale),
                            sort_keys=True,
                            separators=(",", ":"),
                        )
                        + "\n"
                    )
                    count += 1
                teacher_identity = teacher.identity()

        output_sha256 = _sha256(temporary_output)
        manifest = {
            "manifest_version": MANIFEST_VERSION,
            "input_path": str(input_path),
            "input_sha256": input_digest.hexdigest(),
            "output_path": str(output_path),
            "output_sha256": output_sha256,
            "record_count": count,
            "teacher": _teacher_manifest(teacher_identity),
            "label_config": {
                "depth": depth,
                "timeout_seconds": timeout,
                "hash_mb": hash_mb,
                "threads": 1,
                "multipv": 1,
                "cache_reset": "ucinewgame_and_isready_before_each_position",
                "position_order": "input_jsonl_order",
                "output_scale": output_scale,
                "target_scale": target_scale,
                "temperature_cp": TARGET_TEMPERATURE_CP,
                "mate_score_cp": MATE_SCORE_CP,
                "terminal_policy": "checkmate_minus_one_other_game_over_zero",
            },
            "parser": {
                "version": TEACHER_PARSER_VERSION,
                "teacher_source_sha256": _sha256(Path(__file__).resolve().with_name("teacher.py")),
                "labeler_source_sha256": _sha256(Path(__file__).resolve()),
            },
            "label_transform": {
                "name": "tanh_score_over_two_temperature",
                "temperature_cp": TARGET_TEMPERATURE_CP,
                "target_scale": target_scale,
                "mate_score_cp": MATE_SCORE_CP,
            },
            "score_contract": score_contract(target_scale),
        }
        temporary_manifest, manifest_handle = _temporary_file(manifest_path, ".tmp")
        with manifest_handle:
            json.dump(manifest, manifest_handle, indent=2, sort_keys=True)
            manifest_handle.write("\n")

        publish_artifacts(
            ((temporary_output, output_path), (temporary_manifest, manifest_path)),
            manifest_last=manifest_path,
        )
        temporary_manifest = None
        temporary_output = None
        return count
    finally:
        for temporary in (temporary_output, temporary_manifest):
            if temporary is not None:
                temporary.unlink(missing_ok=True)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Phase 6.2 positions JSONL")
    parser.add_argument("--engine", required=True, help="UCI teacher executable")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--depth", type=int, required=True)
    parser.add_argument("--timeout", type=float, default=10.0)
    parser.add_argument("--output-scale", type=float, default=1.0)
    parser.add_argument("--hash-mb", type=int, default=16)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        count = label_positions(
            args.input,
            args.output,
            args.manifest,
            args.engine,
            args.depth,
            args.timeout,
            args.output_scale,
            args.hash_mb,
        )
    except (OSError, TeacherError, ValueError) as error:
        print(f"labeling failed: {error}", file=sys.stderr)
        return 1
    print(f"labeled {count} positions from {args.input}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["MANIFEST_VERSION", "label_positions", "main"]
