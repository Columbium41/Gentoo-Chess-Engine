"""Write labeled-position shards: deterministic gzip JSONL plus a manifest.

Each shard is a self-contained Phase 6 handoff input: the records use the
labeled-JSONL schema and the manifest carries the score contract, teacher
identity, label configuration, output checksum, and record count that
``training.nnue.manifest`` verifies.
"""

from __future__ import annotations

import gzip
import hashlib
import json
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

from training.artifacts import publish_artifacts, validate_artifact_paths
from training.teacher import MATE_SCORE_CP, TARGET_TEMPERATURE_CP, score_contract


SHARD_MANIFEST_VERSION = 1


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def label_transform(target_scale: float) -> dict[str, object]:
    return {
        "name": "tanh_score_over_two_temperature",
        "temperature_cp": TARGET_TEMPERATURE_CP,
        "target_scale": target_scale,
        "mate_score_cp": MATE_SCORE_CP,
    }


def shard_paths(directory: Path, prefix: str, index: int) -> tuple[Path, Path]:
    stem = f"{prefix}-{index:05d}"
    return directory / f"{stem}.jsonl.gz", directory / f"{stem}.manifest.json"


def shard_complete(data_path: Path, manifest_path: Path) -> bool:
    """A shard is complete when its manifest exists and names the data file."""
    if not data_path.is_file() or not manifest_path.is_file():
        return False
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return manifest.get("output_path") == data_path.name


def write_shard(
    records: Iterable[dict[str, object]],
    data_path: Path,
    manifest_path: Path,
    manifest: dict[str, object],
) -> int:
    """Write records and a manifest, publishing both only after success.

    ``manifest`` supplies the provenance fields; this function adds the output
    name, checksum, record count, and source/phase counts. The gzip header has
    no timestamp or filename, so identical records give identical bytes.
    """
    data_path = Path(data_path)
    manifest_path = Path(manifest_path)
    validate_artifact_paths((), (data_path, manifest_path))
    data_path.parent.mkdir(parents=True, exist_ok=True)
    staged_data = data_path.with_name(f".{data_path.name}.tmp")
    staged_manifest = manifest_path.with_name(f".{manifest_path.name}.tmp")
    count = 0
    phases: Counter[str] = Counter()
    sources: Counter[str] = Counter()
    try:
        with staged_data.open("wb") as raw, gzip.GzipFile(
            filename="", mode="wb", fileobj=raw, mtime=0
        ) as handle:
            for record in records:
                handle.write(
                    (json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n").encode()
                )
                count += 1
                phases[str(record.get("phase"))] += 1
                sources[str(record.get("source"))] += 1
        payload = dict(manifest)
        payload.update(
            {
                "manifest_version": SHARD_MANIFEST_VERSION,
                "output_path": data_path.name,
                "output_compression": "gzip",
                "output_sha256": sha256_file(staged_data),
                "record_count": count,
                "counts": {
                    "phase": dict(sorted(phases.items())),
                    "source": dict(sorted(sources.items())),
                },
            }
        )
        staged_manifest.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        publish_artifacts(
            ((staged_data, data_path), (staged_manifest, manifest_path)),
            manifest_last=manifest_path,
        )
        return count
    finally:
        staged_data.unlink(missing_ok=True)
        staged_manifest.unlink(missing_ok=True)


__all__ = [
    "SHARD_MANIFEST_VERSION",
    "label_transform",
    "score_contract",
    "sha256_file",
    "shard_complete",
    "shard_paths",
    "write_shard",
]
