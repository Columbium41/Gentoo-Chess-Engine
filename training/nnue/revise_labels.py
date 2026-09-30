"""Publish a separately identified correction for historical mate-zero labels."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import tempfile
from pathlib import Path
from typing import Sequence

from training.artifacts import publish_artifacts, validate_artifact_paths
from training.teacher import MATE_SCORE_CP, TEACHER_PARSER_VERSION


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _digest_json(value: object) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def revise_mate_zero_labels(
    source_path: Path, source_manifest: Path, output_path: Path, manifest_path: Path
) -> dict[str, object]:
    """Correct stale mate-zero targets without mutating source or membership fields."""
    source_path, source_manifest = Path(source_path), Path(source_manifest)
    output_path, manifest_path = Path(output_path), Path(manifest_path)
    validate_artifact_paths((source_path, source_manifest), (output_path, manifest_path))
    source_manifest_payload = json.loads(source_manifest.read_text(encoding="utf-8"))
    expected_hash = source_manifest_payload.get("output_sha256")
    if expected_hash is None:
        outputs = source_manifest_payload.get("outputs")
        positions = outputs.get("positions") if isinstance(outputs, dict) else None
        expected_hash = positions.get("sha256") if isinstance(positions, dict) else None
    source_hash = _sha256(source_path)
    if expected_hash != source_hash:
        raise ValueError("source label manifest checksum mismatch")

    source_bytes = source_path.read_bytes()
    output_lines: list[bytes] = []
    record_count = 0
    audit: list[dict[str, object]] = []
    for line_number, raw_line in enumerate(source_bytes.splitlines(keepends=True), 1):
        if not raw_line.strip():
            output_lines.append(raw_line)
            continue
        try:
            record = json.loads(raw_line)
        except json.JSONDecodeError as error:
            raise ValueError(f"invalid source JSONL at line {line_number}") from error
        if not isinstance(record, dict):
            raise ValueError(f"source line {line_number} must be a JSON object")
        corrected = False
        raw = record.get("teacher_score")
        if isinstance(raw, dict) and raw.get("kind") == "mate" and raw.get("value") == 0:
            try:
                target_scale = float(record["target_scale"])
                score_cp = int(record["teacher_score_cp"])
                target = float(record["target"])
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"line {line_number}: incomplete mate-zero label") from error
            if not math.isfinite(target_scale) or target_scale <= 0:
                raise ValueError(f"line {line_number}: invalid target scale")
            if score_cp == 0 and target == 0.0:
                try:
                    import chess
                    board = chess.Board(record.get("fen"))
                except (ModuleNotFoundError, ValueError, TypeError) as error:
                    raise ValueError(f"line {line_number}: invalid mate-zero FEN") from error
                if not board.is_valid() or not board.is_checkmate():
                    raise ValueError(f"line {line_number}: mate zero is not a checkmated position")
                before_hash = _digest_json(record)
                before_score_cp, before_target = score_cp, target
                record["teacher_score_cp"] = -MATE_SCORE_CP
                record["target"] = -1.0
                corrected = True
                after_hash = _digest_json(record)
                audit.append({
                    "line": line_number,
                    "game_id": record.get("game_id"),
                    "root_game_id": record.get("root_game_id", record.get("game_id")),
                    "zobrist": record.get("zobrist"),
                    "before": {"teacher_score_cp": before_score_cp, "target": before_target},
                    "after": {"teacher_score_cp": -MATE_SCORE_CP, "target": -1.0},
                    "before_sha256": before_hash,
                    "after_sha256": after_hash,
                })
            elif score_cp != -MATE_SCORE_CP or target != -1.0:
                raise ValueError(f"line {line_number}: mate-zero label is contradictory")
        if corrected:
            output_lines.append(
                (json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n").encode("utf-8")
            )
        else:
            output_lines.append(raw_line)
        record_count += 1

    output_bytes = source_bytes if not audit else b"".join(output_lines)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output_path.parent, prefix=f".{output_path.name}.",
                                     suffix=".tmp", delete=False) as handle:
        temporary_output = Path(handle.name)
        handle.write(output_bytes)
    try:
        output_hash = _sha256(temporary_output)
        payload = {
            "revision_version": 1,
            "kind": "nnue-label-correction",
            "source_path": str(source_path),
            "source_manifest_path": str(source_manifest),
            "source_sha256": source_hash,
            "source_manifest_sha256": _sha256(source_manifest),
            "output_path": str(output_path),
            "output_sha256": output_hash,
            "record_count": record_count,
            "correction_count": len(audit),
            "correction": "mate-zero-to-checkmated-side-target-minus-one",
            "record_count_source": source_manifest_payload.get("record_count"),
            "teacher": source_manifest_payload.get("teacher"),
            "score_contract": source_manifest_payload.get("score_contract"),
            "label_config": source_manifest_payload.get("label_config"),
            "parser_version": TEACHER_PARSER_VERSION,
            "parser_source_sha256": _sha256(Path(__file__).resolve().parents[1] / "teacher.py"),
            "labeler_source_sha256": _sha256(Path(__file__).resolve()),
            "parser": {
                "version": TEACHER_PARSER_VERSION,
                "teacher_source_sha256": _sha256(Path(__file__).resolve().parents[1] / "teacher.py"),
                "labeler_source_sha256": _sha256(Path(__file__).resolve()),
            },
            "label_transform": {
                "name": "tanh_score_over_two_temperature",
                "temperature_cp": 400.0,
                "target_scale": source_manifest_payload.get("score_contract", {}).get("target_scale")
                if isinstance(source_manifest_payload.get("score_contract"), dict) else None,
                "mate_score_cp": MATE_SCORE_CP,
            },
            "preserved_fields": ["game_id", "root_game_id", "zobrist", "fen", "ply", "source", "phase"],
            "audit": audit,
        }
        with tempfile.NamedTemporaryFile(dir=manifest_path.parent, prefix=f".{manifest_path.name}.",
                                         suffix=".tmp", mode="w", encoding="utf-8",
                                         delete=False) as handle:
            temporary_manifest = Path(handle.name)
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
        publish_artifacts(
            ((temporary_output, output_path), (temporary_manifest, manifest_path)),
            manifest_last=manifest_path,
        )
    finally:
        temporary_output.unlink(missing_ok=True)
        if "temporary_manifest" in locals():
            temporary_manifest.unlink(missing_ok=True)
    return payload


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("source_manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("manifest", type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        payload = revise_mate_zero_labels(args.source, args.source_manifest,
                                          args.output, args.manifest)
    except (OSError, ValueError, json.JSONDecodeError) as error:
        print(f"label revision failed: {error}", file=sys.stderr)
        return 1
    print(f"published {payload['correction_count']} mate-zero corrections to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["main", "revise_mate_zero_labels"]
