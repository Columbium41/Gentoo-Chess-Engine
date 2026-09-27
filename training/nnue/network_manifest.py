"""Verify provenance sidecars for exported NNUE candidates."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .format import read_header


NETWORK_MANIFEST_VERSION = 1
NETWORK_MANIFEST_KIND = "nnue-candidate"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_json(value: object) -> str:
    payload = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def verify_network_manifest(
    network_path: Path, manifest_path: Path | None = None
) -> dict[str, object]:
    """Verify candidate provenance and that it describes the supplied file."""
    network_path = Path(network_path)
    if manifest_path is None:
        manifest_path = network_path.with_suffix(".manifest.json")
    manifest_path = Path(manifest_path)
    try:
        value = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"invalid network manifest: {manifest_path}") from error
    if not isinstance(value, dict):
        raise ValueError("network manifest must contain a JSON object")
    if (value.get("manifest_version") != NETWORK_MANIFEST_VERSION or
            value.get("kind") != NETWORK_MANIFEST_KIND):
        raise ValueError("unsupported NNUE candidate manifest")

    network = value.get("network")
    if not isinstance(network, dict):
        raise ValueError("network manifest is missing network metadata")
    expected_hash = network.get("sha256")
    if (not isinstance(expected_hash, str) or len(expected_hash) != 64 or
            any(char not in "0123456789abcdefABCDEF" for char in expected_hash)):
        raise ValueError("network manifest has an invalid network checksum")
    if _sha256(network_path) != expected_hash.lower():
        raise ValueError("network checksum does not match manifest")

    header = read_header(network_path)
    weight_format = value.get("format")
    architecture = value.get("architecture")
    scales = value.get("quantization_scales")
    score_contract = value.get("score_contract")
    training = value.get("training")
    checkpoint = value.get("checkpoint")
    if not isinstance(weight_format, dict):
        raise ValueError("network manifest is missing format metadata")
    if not isinstance(architecture, dict) or not isinstance(scales, dict):
        raise ValueError("network manifest is missing architecture or scale metadata")
    if not isinstance(score_contract, dict) or not isinstance(training, dict):
        raise ValueError("network manifest is missing training or score metadata")
    if not isinstance(checkpoint, dict):
        raise ValueError("network manifest is missing checkpoint metadata")
    if (weight_format.get("magic") != header.magic.decode("ascii") or
            weight_format.get("version") != header.version or
            weight_format.get("header_size") != header.header_size or
            value.get("feature_layout_id") != header.feature_layout_id or
            value.get("output_scale") != header.output_scale or
            network.get("payload_crc32") != header.payload_crc32 or
            network.get("payload_size") != header.payload_size or
            architecture.get("feature_count") != header.feature_count or
            architecture.get("accumulator_size") != header.accumulator_size or
            architecture.get("hidden_size") != header.hidden_size or
            scales.get("transformer") != header.transformer_scale or
            scales.get("dense") != header.dense_scale or
            score_contract.get("perspective") != "side_to_move" or
            score_contract.get("model_output_units") != "normalized_evaluator_units" or
            score_contract.get("output_scale") != header.output_scale):
        raise ValueError("network manifest metadata does not match network file")

    config = training.get("config")
    if (not isinstance(config, dict) or
            training.get("config_sha256") != _sha256_json(config)):
        raise ValueError("network manifest training config checksum is invalid")
    dataset_hash = training.get("dataset_manifest_sha256")
    dataset_reference = value.get("dataset_manifest")
    if (isinstance(dataset_reference, dict) and
            dataset_reference.get("sha256") is not None and
            dataset_reference.get("sha256") != dataset_hash):
        raise ValueError("network manifest dataset checksum does not match reference")
    for label, digest in (
        ("dataset", dataset_hash),
        ("checkpoint", checkpoint.get("sha256")),
    ):
        if (not isinstance(digest, str) or len(digest) != 64 or
                any(char not in "0123456789abcdefABCDEF" for char in digest)):
            raise ValueError(f"network manifest has an invalid {label} checksum")
    return value


__all__ = [
    "NETWORK_MANIFEST_KIND",
    "NETWORK_MANIFEST_VERSION",
    "verify_network_manifest",
]
