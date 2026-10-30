"""Verify provenance sidecars for exported NNUE candidates."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

from .format import validate_runtime_load
from .spec import OUTPUT_BUCKET_FORMULA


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


def _digest(value: object, label: str) -> str:
    if (not isinstance(value, str) or len(value) != 64 or
            any(char not in "0123456789abcdefABCDEF" for char in value)):
        raise ValueError(f"network manifest has an invalid {label} checksum")
    return value.lower()


def verify_network_manifest(
    network_path: Path, manifest_path: Path | None = None, *, allow_fixture: bool = False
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

    from . import format_v3
    v3 = format_v3.file_version(network_path) == format_v3.V3_VERSION
    header = (format_v3.validate_runtime_load if v3 else validate_runtime_load)(network_path)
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
    fixture = value.get("compatibility") == "fixture-v1"
    if fixture and not allow_fixture:
        raise ValueError("fixture network manifests require allow_fixture=True")
    if not fixture and value.get("format", {}).get("payload_order") != (
        list(format_v3.V3_PAYLOAD_ORDER) if v3 else [
            "white_bias", "black_bias", "white_transformer", "black_transformer",
            "linear1", "linear1_bias", "linear2", "linear2_bias", "output", "output_bias",
        ]):
        raise ValueError("network manifest payload order is invalid")
    if not fixture and value.get("format", {}).get("quantization_bits") != {
        "transformer": header.transformer_bits, "dense": header.dense_bits,
    }:
        raise ValueError("network manifest quantization bits do not match network file")
    if not fixture:
        try:
            inverse_ok = math.isclose(
                float(score_contract["teacher_target_scale"]),
                1.0 / header.output_scale, rel_tol=1e-7, abs_tol=1e-12,
            ) and math.isclose(
                float(score_contract["dataset_target_scale"]),
                float(score_contract["teacher_target_scale"]),
                rel_tol=1e-9, abs_tol=1e-12,
            )
        except (KeyError, TypeError, ValueError):
            inverse_ok = False
        if (score_contract.get("runtime_score_units") != "integer_runtime_score" or
                score_contract.get("teacher_target_units") != "normalized_evaluator_units" or
                score_contract.get("runtime_rounding") != "half_away_from_zero" or
                score_contract.get("uci_cp_conversion") != "none" or not inverse_ok):
            raise ValueError("network manifest score contract is incomplete or inconsistent")
    expected_layers = [header.accumulator_size * 2, header.hidden_size, header.hidden_size, 1]
    if v3:
        from .model_v3 import FC0_OUTPUTS, FC1_INPUTS, V3_ARCHITECTURE
        expected_layers = [header.accumulator_size, FC0_OUTPUTS, FC1_INPUTS,
                           header.hidden_size, 1]
        if (architecture.get("feature_set") != "HalfKAv2_hm" or
                (not fixture and training.get("config", {}).get("architecture")
                 != V3_ARCHITECTURE)):
            raise ValueError("network manifest architecture does not match the v3 file")
    elif "feature_set" in architecture:
        raise ValueError("network manifest architecture does not match network file")
    # v2 (output buckets) and v3 manifests record the count and formula; v1
    # ones have neither key.
    if header.output_buckets > 1 or v3:
        if (architecture.get("output_buckets") != header.output_buckets or
                architecture.get("output_bucket_formula") != OUTPUT_BUCKET_FORMULA):
            raise ValueError("network manifest output buckets do not match network file")
    elif "output_buckets" in architecture or "output_bucket_formula" in architecture:
        raise ValueError("network manifest output buckets do not match network file")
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
            (not fixture and architecture.get("layers") != expected_layers) or
            scales.get("transformer") != header.transformer_scale or
            scales.get("dense") != header.dense_scale or
            value.get("output_units") != "normalized_evaluator_units" or
            score_contract.get("perspective") != "side_to_move" or
            score_contract.get("model_output_units") != "normalized_evaluator_units" or
            score_contract.get("output_scale") != header.output_scale):
        raise ValueError("network manifest metadata does not match network file")

    config = training.get("config")
    if (not isinstance(config, dict) or
            training.get("config_sha256") != _sha256_json(config)):
        raise ValueError("network manifest training config checksum is invalid")
    for name, expected in (
        ("feature_count", header.feature_count),
        ("accumulator_size", header.accumulator_size),
        ("hidden_size", header.hidden_size),
    ):
        if not fixture and config.get(name) != expected:
            raise ValueError(f"network manifest training {name} does not match architecture")
    if not fixture and config.get("output_buckets", 1) != header.output_buckets:
        raise ValueError("network manifest training output_buckets does not match architecture")
    run_record = training.get("run_record")
    if run_record is not None and (
        not isinstance(run_record, dict) or run_record.get("run_record_version") != 1 or
        run_record.get("config_sha256") != training.get("config_sha256") or
        not isinstance(run_record.get("invocation"), dict) or
        run_record["invocation"].get("source") not in {"captured", "reconstructed"} or
        not isinstance(run_record.get("code"), dict) or
        not isinstance(run_record.get("dependencies"), dict) or
        not isinstance(run_record.get("threads"), dict)
    ):
        raise ValueError("network manifest run record is incomplete or mismatched")
    dataset_hash = training.get("dataset_manifest_sha256")
    dataset_reference = value.get("dataset_manifest")
    if not fixture and not isinstance(dataset_reference, dict):
        raise ValueError("network manifest is missing dataset provenance")
    if (isinstance(dataset_reference, dict) and
            dataset_reference.get("sha256") is not None and
            dataset_reference.get("sha256") != dataset_hash):
        raise ValueError("network manifest dataset checksum does not match reference")
    if not fixture and (
        not isinstance(dataset_reference, dict) or
        not isinstance(dataset_reference.get("sha256"), str) or
        dataset_reference.get("verification") not in {"verified_local", "identity_only"}
    ):
        raise ValueError("network manifest dataset identity is incomplete")
    _digest(dataset_hash, "dataset")
    _digest(checkpoint.get("sha256"), "checkpoint")
    checkpoint_path = checkpoint.get("path")
    if isinstance(checkpoint_path, str) and Path(checkpoint_path).is_file():
        if _sha256(Path(checkpoint_path)) != checkpoint["sha256"].lower():
            raise ValueError("network manifest checkpoint checksum does not match local file")
    for name in ("dataset_manifest", "config_manifest"):
        reference = value.get(name)
        if reference is not None and (
            not isinstance(reference, dict) or not isinstance(reference.get("path"), str) or
            not Path(reference["path"]).is_absolute() or
            reference.get("verification") not in {"verified_local", "identity_only"}
        ):
            raise ValueError(f"network manifest {name} provenance is invalid")
        if isinstance(reference, dict) and reference.get("sha256") is not None:
            _digest(reference["sha256"], name)
            reference_path = Path(reference["path"])
            if reference_path.is_file() and _sha256(reference_path) != reference["sha256"].lower():
                raise ValueError(f"network manifest {name} checksum does not match local file")
            if name == "dataset_manifest" and reference_path.is_file() and not fixture:
                try:
                    dataset_value = json.loads(reference_path.read_text(encoding="utf-8"))
                    dataset_contract = dataset_value["score_contract"]
                    target_scale = float(dataset_contract["target_scale"])
                except (UnicodeError, json.JSONDecodeError, KeyError, TypeError, ValueError) as error:
                    raise ValueError("network manifest dataset target scale is invalid") from error
                try:
                    declared_scale = float(score_contract["dataset_target_scale"])
                except (KeyError, TypeError, ValueError) as error:
                    raise ValueError("network manifest score contract has no dataset target scale") from error
                if (not math.isfinite(target_scale) or target_scale <= 0 or
                        not math.isclose(target_scale, declared_scale, rel_tol=1e-9, abs_tol=1e-12)):
                    raise ValueError("network manifest dataset target scale does not match local manifest")
    if not isinstance(checkpoint.get("path"), str) or not Path(checkpoint["path"]).is_absolute():
        raise ValueError("network manifest checkpoint path is not resolved")
    if not isinstance(network.get("path"), str) or not Path(network["path"]).is_absolute():
        raise ValueError("network manifest network path is not resolved")
    return value


__all__ = [
    "NETWORK_MANIFEST_KIND",
    "NETWORK_MANIFEST_VERSION",
    "verify_network_manifest",
]
