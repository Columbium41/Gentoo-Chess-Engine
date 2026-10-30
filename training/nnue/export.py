"""Export a trained HalfKP checkpoint to the C++ NNUE v1 format.

A checkpoint trained with output buckets (``output_buckets`` > 1 in its
training config) is written as v2; every other checkpoint is written as v1,
byte-identical to before. A checkpoint whose config has ``"architecture":
"halfka_v3"`` is written as v3 (``format_v3``, ``docs/nnue-v3-format.md``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import struct
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ..artifacts import publish_artifacts, transitive_provenance_paths, validate_artifact_paths

from .format import (
    FEATURE_LAYOUT_ID,
    PAYLOAD_ORDER,
    WeightFileHeader,
    write_weight_file,
)
from .network_manifest import NETWORK_MANIFEST_KIND, NETWORK_MANIFEST_VERSION
from .spec import MAX_OUTPUT_BUCKETS, OUTPUT_BUCKET_FORMULA


_STATE_KEYS = (
    "white_bias",
    "black_bias",
    "white_transformer.weight",
    "black_transformer.weight",
    "linear1.weight",
    "linear1.bias",
    "linear2.weight",
    "linear2.bias",
    "output.weight",
    "output.bias",
)


def _float32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(value)))[0]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _sha256_json(value: object) -> str:
    try:
        encoded = json.dumps(
            value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    except (TypeError, ValueError) as error:
        raise ValueError("training config must be finite JSON data") from error
    return hashlib.sha256(encoded).hexdigest()


def _shape(value: Any) -> tuple[int, ...]:
    if isinstance(value, Mapping) and "shape" in value:
        return tuple(int(item) for item in value["shape"])
    shape = getattr(value, "shape", None)
    if shape is not None:
        return tuple(int(item) for item in shape)
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        if not value:
            return (0,)
        child = _shape(value[0])
        return (len(value),) + child
    return ()


def _flatten(value: Any) -> list[float]:
    if isinstance(value, Mapping) and "values" in value:
        value = value["values"]
    detach = getattr(value, "detach", None)
    if detach is not None:
        value = detach().cpu().reshape(-1).tolist()
    elif hasattr(value, "reshape") and hasattr(value, "tolist"):
        value = value.reshape(-1).tolist()
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        result: list[float] = []
        for item in value:
            result.extend(_flatten(item))
        return result
    try:
        number = _float32(float(value))
    except (TypeError, ValueError, struct.error) as error:
        raise ValueError("checkpoint contains a non-numeric tensor value") from error
    if not math.isfinite(number):
        raise ValueError("checkpoint contains a non-finite tensor value")
    return [number]


def _normalise_state_dict(state: Mapping[str, Any],
                          architecture: str | None = None) -> dict[str, Any]:
    normalised = {}
    for key, value in state.items():
        name = str(key)
        while name.startswith("module."):
            name = name[7:]
        normalised[name] = value
    if architecture is not None:
        from .model_v3 import STATE_KEYS, V3_ARCHITECTURE, fold_factorizer
        if architecture != V3_ARCHITECTURE:
            raise ValueError(f"unsupported architecture {architecture!r}")
        missing = [key for key in STATE_KEYS if key not in normalised]
        if missing:
            raise ValueError("checkpoint is missing: " + ", ".join(missing))
        return fold_factorizer(normalised)
    missing = [key for key in _STATE_KEYS if key not in normalised]
    if missing:
        raise ValueError("checkpoint is missing: " + ", ".join(missing))
    if "factor_transformer.weight" not in normalised:
        return normalised
    # Training-only factorizer rows become ordinary HalfKP weights, so export
    # and parity see exactly the network the engine will run.
    from .model import fold_factorizer
    return fold_factorizer(normalised)


def _load_checkpoint(path: Path) -> tuple[dict[str, Any], Mapping[str, Any]]:
    if path.suffix.lower() == ".json":
        checkpoint = json.loads(path.read_text(encoding="utf-8"))
    else:
        try:
            import torch
        except ModuleNotFoundError as error:
            raise RuntimeError(
                "PyTorch is required to load non-JSON NNUE checkpoints"
            ) from error
        try:
            checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        except TypeError:  # PyTorch versions before the weights_only argument.
            checkpoint = torch.load(path, map_location="cpu")

    metadata: dict[str, Any] = {}
    if hasattr(checkpoint, "state_dict") and callable(checkpoint.state_dict):
        state = checkpoint.state_dict()
    elif isinstance(checkpoint, Mapping):
        metadata_value = checkpoint.get("metadata", {})
        if isinstance(metadata_value, Mapping):
            metadata = dict(metadata_value)
        if "config" in checkpoint:
            metadata["training_config"] = checkpoint["config"]
        if "dataset_manifest_sha256" in checkpoint:
            metadata["dataset_manifest_sha256"] = checkpoint[
                "dataset_manifest_sha256"
            ]
        for key in ("validation_identity", "selection", "run_record"):
            if key in checkpoint and key not in metadata:
                metadata[key] = checkpoint[key]
        state = checkpoint
        for key in ("state_dict", "model_state_dict", "model"):
            candidate = checkpoint.get(key)
            if isinstance(candidate, Mapping):
                state = candidate
                break
            if hasattr(candidate, "state_dict") and callable(candidate.state_dict):
                state = candidate.state_dict()
                break
    else:
        raise ValueError("checkpoint must contain a state dict")
    if not isinstance(state, Mapping):
        raise ValueError("checkpoint state dict is not a mapping")
    config = metadata.get("training_config")
    architecture = config.get("architecture") if isinstance(config, Mapping) else None
    return _normalise_state_dict(state, architecture), metadata


def _reference(
    value: Any, base: Path, *, expected_sha256: str | None = None,
    legacy_repo_root: Path | None = None,
) -> dict[str, str | None] | None:
    if value is None:
        return None
    if isinstance(value, Mapping):
        raw_path = value.get("path")
        given_hash = value.get("sha256")
    else:
        raw_path = value
        given_hash = None
    if raw_path is None:
        return None
    path = Path(str(raw_path))
    if not path.is_absolute():
        path = base / path
    path = path.expanduser().resolve(strict=False)
    if not path.is_file() and legacy_repo_root is not None and not Path(str(raw_path)).is_absolute():
        repo_root = legacy_repo_root.resolve(strict=False)
        legacy_path = (repo_root / str(raw_path)).resolve(strict=False)
        if (legacy_path.is_relative_to(repo_root) and legacy_path.is_file()
                and expected_sha256 is not None
                and _sha256(legacy_path) == expected_sha256.lower()):
            path = legacy_path
    actual_hash = _sha256(path) if path.is_file() else None
    if given_hash is not None:
        if (not isinstance(given_hash, str) or len(given_hash) != 64 or
                any(char not in "0123456789abcdefABCDEF" for char in given_hash)):
            raise ValueError("manifest reference has an invalid SHA-256")
        if actual_hash is not None and actual_hash != given_hash.lower():
            raise ValueError("manifest reference SHA-256 does not match file")
    return {
        "path": str(path),
        "sha256": given_hash.lower() if given_hash is not None else actual_hash,
        "verification": "verified_local" if actual_hash is not None else "identity_only",
    }


def _training_metadata(
    metadata: Mapping[str, Any], base: Path
) -> dict[str, Any]:
    config = metadata.get("training_config")
    if not isinstance(config, Mapping):
        raise ValueError("checkpoint is missing training config")
    config = dict(config)
    config_hash = _sha256_json(config)

    dataset_hash = metadata.get("dataset_manifest_sha256")
    if (not isinstance(dataset_hash, str) or len(dataset_hash) != 64 or
            any(char not in "0123456789abcdefABCDEF" for char in dataset_hash)):
        raise ValueError("checkpoint is missing dataset manifest SHA-256")
    dataset_hash = dataset_hash.lower()
    repo_root = Path(__file__).resolve().parents[2]
    dataset = _reference(
        metadata.get("dataset_manifest"), base, expected_sha256=dataset_hash,
        legacy_repo_root=repo_root,
    )
    if dataset is None or dataset["verification"] != "verified_local":
        raise ValueError("dataset manifest must be available to verify its target scale")
    if (dataset is not None and dataset["sha256"] is not None and
            dataset["sha256"] != dataset_hash):
        raise ValueError("checkpoint dataset manifest hashes do not match")
    try:
        dataset_value = json.loads(Path(str(dataset["path"])).read_text(encoding="utf-8"))
        contract = dataset_value.get("score_contract") if isinstance(dataset_value, dict) else None
        target_scale = float(contract["target_scale"]) if isinstance(contract, dict) else float("nan")
    except (OSError, UnicodeError, json.JSONDecodeError, TypeError, ValueError, KeyError):
        target_scale = float("nan")
    if not math.isfinite(target_scale) or target_scale <= 0:
        raise ValueError("dataset manifest is missing a finite positive target scale")
    if "dataset_target_scale" in metadata and not math.isclose(
        float(metadata["dataset_target_scale"]), target_scale, rel_tol=1e-9, abs_tol=1e-12
    ):
        raise ValueError("checkpoint dataset target scale does not match manifest")
    run_record = metadata.get("run_record")
    if run_record is not None:
        invocation = run_record.get("invocation") if isinstance(run_record, Mapping) else None
        if (not isinstance(run_record, Mapping) or run_record.get("run_record_version") != 1 or
                run_record.get("config_sha256") != config_hash or
                not isinstance(invocation, Mapping) or
                invocation.get("source") not in {"captured", "reconstructed"} or
                not isinstance(run_record.get("code"), Mapping) or
                not isinstance(run_record.get("dependencies"), Mapping) or
                not isinstance(run_record.get("threads"), Mapping)):
            raise ValueError("checkpoint run record is incomplete or mismatches training config")
    return {
        "config": config,
        "config_sha256": config_hash,
        "dataset_manifest": dataset,
        "dataset_manifest_sha256": dataset_hash,
        "dataset_target_scale": target_scale,
        "config_manifest": _reference(metadata.get("config_manifest"), base),
        **{
            key: dict(metadata[key]) for key in ("validation_identity", "selection", "run_record")
            if isinstance(metadata.get(key), Mapping)
        },
    }


def _manifest(
    checkpoint: Path,
    output: Path,
    header: WeightFileHeader,
    metadata: Mapping[str, Any],
    training: Mapping[str, Any],
    network_file: Path | None = None,
) -> dict[str, Any]:
    config = training.get("config_manifest")
    architecture = {
        "feature_count": header.feature_count,
        "accumulator_size": header.accumulator_size,
        "hidden_size": header.hidden_size,
        "layers": [
            header.accumulator_size * 2,
            header.hidden_size,
            header.hidden_size,
            1,
        ],
    }
    if header.output_buckets > 1:
        # Recorded only for v2, so v1 manifests are unchanged. `layers` is
        # one bucket's dense stack.
        architecture["output_buckets"] = header.output_buckets
        architecture["output_bucket_formula"] = OUTPUT_BUCKET_FORMULA
    return {
        "manifest_version": NETWORK_MANIFEST_VERSION,
        "kind": NETWORK_MANIFEST_KIND,
        "format": {
            "magic": header.magic.decode("ascii"),
            "version": header.version,
            "header_size": header.header_size,
            "payload_order": list(PAYLOAD_ORDER),
            "quantization_bits": {
                "transformer": header.transformer_bits,
                "dense": header.dense_bits,
            },
        },
        "feature_layout_id": header.feature_layout_id,
        "architecture": architecture,
        "quantization_scales": {
            "transformer": header.transformer_scale,
            "dense": header.dense_scale,
        },
        "output_scale": header.output_scale,
        "output_units": "normalized_evaluator_units",
        "score_contract": {
            "model_output_units": "normalized_evaluator_units",
            "runtime_score_units": "integer_runtime_score",
            "output_scale": header.output_scale,
            "perspective": "side_to_move",
            "teacher_target_scale": training["dataset_target_scale"],
            "teacher_target_units": "normalized_evaluator_units",
            "runtime_rounding": "half_away_from_zero",
            "uci_cp_conversion": "none",
            "dataset_target_scale": training["dataset_target_scale"],
        },
        "checkpoint": {
            "path": str(checkpoint.resolve()),
            "sha256": _sha256(checkpoint),
        },
        "dataset_manifest": training["dataset_manifest"],
        "config_manifest": config,
        "training": {
            "config": training["config"],
            "config_sha256": training["config_sha256"],
            "dataset_manifest_sha256": training["dataset_manifest_sha256"],
            **{
                key: training[key] for key in ("validation_identity", "selection", "run_record")
                if key in training
            },
        },
        "network": {
            "path": str(output.resolve()),
            "sha256": _sha256(network_file or output),
            "payload_size": header.payload_size,
            "payload_crc32": header.payload_crc32,
            "payload_crc32_hex": f"{header.payload_crc32:08x}",
        },
    }


def export_checkpoint(
    checkpoint: Path,
    output: Path,
    manifest: Path,
    *,
    transformer_scale: float | None = None,
    dense_scale: float | None = None,
    output_scale: float,
) -> None:
    """Export a checkpoint and write its stable, score-unit manifest.

    v1/v2 need ``transformer_scale`` and ``dense_scale``; a ``halfka_v3``
    checkpoint is written as v3, whose scales are fixed (127 and 64).
    """
    checkpoint = Path(checkpoint).expanduser().resolve(strict=False)
    output = Path(output).expanduser().resolve(strict=False)
    manifest = Path(manifest).expanduser().resolve(strict=False)
    validate_artifact_paths([checkpoint], [output, manifest])
    state, metadata = _load_checkpoint(checkpoint)
    training = _training_metadata(metadata, checkpoint.parent)
    target_scale = float(training["dataset_target_scale"])
    if not math.isfinite(float(output_scale)) or float(output_scale) <= 0:
        raise ValueError("output scale must be finite and positive")
    if not math.isclose(target_scale, 1.0 / output_scale, rel_tol=1e-7, abs_tol=1e-12):
        raise ValueError("dataset target scale does not match inverse output scale")
    inputs = [checkpoint]
    for reference_name in ("dataset_manifest", "config_manifest"):
        reference = training.get(reference_name)
        if isinstance(reference, Mapping) and reference.get("path"):
            inputs.append(Path(str(reference["path"])))
    inputs.extend(transitive_provenance_paths(
        [Path(item) for item in inputs[1:]], documents=[(metadata, checkpoint.parent)]))
    validate_artifact_paths(inputs, [output, manifest])
    if training["config"].get("architecture") is not None:
        _export_v3(checkpoint, output, manifest, state, metadata, training,
                   transformer_scale=transformer_scale, dense_scale=dense_scale,
                   output_scale=output_scale)
        return
    if transformer_scale is None or dense_scale is None:
        raise ValueError("v1/v2 export needs a transformer scale and a dense scale")

    shapes = {key: _shape(state[key]) for key in _STATE_KEYS}
    accumulator_size = shapes["white_bias"][0] if shapes["white_bias"] else 0
    transformer_shape = shapes["white_transformer.weight"]
    linear1_shape = shapes["linear1.weight"]
    linear2_shape = shapes["linear2.weight"]
    output_shape = shapes["output.weight"]
    if len(transformer_shape) != 2 or len(linear1_shape) != 2:
        raise ValueError("checkpoint transformer and linear1 tensors need two dimensions")
    feature_count, transformer_width = transformer_shape
    if transformer_width != accumulator_size:
        raise ValueError("transformer width does not match the accumulator size")
    if len(linear2_shape) != 2 or len(output_shape) != 2:
        raise ValueError("checkpoint dense tensors need two dimensions")
    config = training["config"]
    buckets = config.get("output_buckets", 1)
    if (isinstance(buckets, bool) or not isinstance(buckets, int)
            or not 1 <= buckets <= MAX_OUTPUT_BUCKETS):
        raise ValueError(f"training config output_buckets must be in [1, {MAX_OUTPUT_BUCKETS}]")
    if linear1_shape[0] % buckets:
        raise ValueError("linear1 rows do not match the output bucket count")
    hidden_size = linear1_shape[0] // buckets
    if linear1_shape[1] != accumulator_size * 2:
        raise ValueError("linear1 input width does not match the accumulators")
    if linear2_shape != (buckets * hidden_size, hidden_size):
        raise ValueError("linear2 dimensions do not match linear1")
    if output_shape != (buckets, hidden_size):
        raise ValueError("output dimensions do not match linear2")
    for name, expected in (
        ("feature_count", feature_count),
        ("accumulator_size", accumulator_size),
        ("hidden_size", hidden_size),
    ):
        if config.get(name) != expected:
            raise ValueError(f"training config {name} does not match checkpoint")
    expected_shapes = {
        "white_bias": (accumulator_size,),
        "black_bias": (accumulator_size,),
        "black_transformer.weight": transformer_shape,
        "linear1.bias": (buckets * hidden_size,),
        "linear2.bias": (buckets * hidden_size,),
        "output.bias": (buckets,),
    }
    for key, expected in expected_shapes.items():
        if shapes[key] != expected:
            raise ValueError(f"{key} has shape {shapes[key]}, expected {expected}")

    values: dict[str, Sequence[float] | float] = {
        "white_bias": _flatten(state["white_bias"]),
        "black_bias": _flatten(state["black_bias"]),
        "white_transformer": _flatten(state["white_transformer.weight"]),
        "black_transformer": _flatten(state["black_transformer.weight"]),
        "linear1": _flatten(state["linear1.weight"]),
        "linear1_bias": _flatten(state["linear1.bias"]),
        "linear2": _flatten(state["linear2.weight"]),
        "linear2_bias": _flatten(state["linear2.bias"]),
        "output": _flatten(state["output.weight"]),
        "output_bias": (_flatten(state["output.bias"]) if buckets > 1
                        else _flatten(state["output.bias"])[0]),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    staged: list[tuple[Path, Path]] = []
    try:
        net_fd, net_name = tempfile.mkstemp(prefix=f".{output.name}.", suffix=".tmp", dir=output.parent)
        os.close(net_fd)
        network_stage = Path(net_name)
        staged.append((network_stage, output))
        header = write_weight_file(
            network_stage, values, feature_count=feature_count,
            accumulator_size=accumulator_size, hidden_size=hidden_size,
            transformer_scale=transformer_scale, dense_scale=dense_scale,
            output_scale=output_scale, output_buckets=buckets,
        )
        manifest_fd, manifest_name = tempfile.mkstemp(
            prefix=f".{manifest.name}.", suffix=".tmp", dir=manifest.parent
        )
        os.close(manifest_fd)
        manifest_stage = Path(manifest_name)
        staged.append((manifest_stage, manifest))
        manifest_stage.write_text(
            json.dumps(_manifest(checkpoint, output, header, metadata, training, network_stage), indent=2)
            + "\n", encoding="utf-8",
        )
        publish_artifacts(staged, manifest_last=manifest)
    finally:
        for stage, _ in staged:
            stage.unlink(missing_ok=True)


def _float_array(value: Any):
    import numpy as np
    detach = getattr(value, "detach", None)
    if detach is not None:
        value = detach().cpu().numpy()
    array = np.asarray(value, dtype=np.float32)
    if not np.isfinite(array).all():
        raise ValueError("checkpoint contains a non-finite tensor value")
    return array


def _v3_float_tensors(state: Mapping[str, Any], config: Mapping[str, Any]) -> dict[str, Any]:
    """Folded v3 state as ``format_v3.quantized_shapes`` float arrays."""
    from .features_v3 import HALFKA_FEATURE_COUNT
    from .model_v3 import FC0_OUTPUTS, FC1_INPUTS, FC1_OUTPUTS, validate_v3_accumulator
    width = validate_v3_accumulator(config.get("accumulator_size"))
    buckets = config.get("output_buckets", 1)
    if (isinstance(buckets, bool) or not isinstance(buckets, int)
            or not 1 <= buckets <= MAX_OUTPUT_BUCKETS):
        raise ValueError(f"training config output_buckets must be in [1, {MAX_OUTPUT_BUCKETS}]")
    if config.get("feature_count") != HALFKA_FEATURE_COUNT:
        raise ValueError("training config feature_count does not match HalfKAv2_hm")
    if config.get("hidden_size") != FC1_OUTPUTS:
        raise ValueError("training config hidden_size must be 32 for v3")
    expected = {
        "transformer.weight": (HALFKA_FEATURE_COUNT, width), "bias": (width,),
        "fc0.weight": (buckets * FC0_OUTPUTS, width), "fc0.bias": (buckets * FC0_OUTPUTS,),
        "fc1.weight": (buckets * FC1_OUTPUTS, FC1_INPUTS), "fc1.bias": (buckets * FC1_OUTPUTS,),
        "fc2.weight": (buckets, FC1_OUTPUTS), "fc2.bias": (buckets,),
    }
    arrays = {key: _float_array(state[key]) for key in expected}
    for key, shape in expected.items():
        if arrays[key].shape != shape:
            raise ValueError(f"{key} has shape {arrays[key].shape}, expected {shape}")
    return {
        "ft_bias": arrays["bias"], "ft_weight": arrays["transformer.weight"],
        "fc0_bias": arrays["fc0.bias"].reshape(buckets, FC0_OUTPUTS),
        "fc0_weight": arrays["fc0.weight"].reshape(buckets, FC0_OUTPUTS, width),
        "fc1_bias": arrays["fc1.bias"].reshape(buckets, FC1_OUTPUTS),
        "fc1_weight": arrays["fc1.weight"].reshape(buckets, FC1_OUTPUTS, FC1_INPUTS),
        "fc2_bias": arrays["fc2.bias"].reshape(buckets, 1),
        "fc2_weight": arrays["fc2.weight"].reshape(buckets, 1, FC1_OUTPUTS),
    }


def _export_v3(checkpoint: Path, output: Path, manifest: Path, state: Mapping[str, Any],
               metadata: Mapping[str, Any], training: Mapping[str, Any], *,
               transformer_scale: float | None, dense_scale: float | None,
               output_scale: float) -> None:
    """Quantize a ``halfka_v3`` checkpoint and publish the v3 file and manifest."""
    from .format_v3 import (DENSE_SCALE, TRANSFORMER_SCALE, V3_PAYLOAD_ORDER,
                            quantize_network, write_v3)
    from .model_v3 import FC0_OUTPUTS, FC1_INPUTS, FC1_OUTPUTS
    if ((transformer_scale is not None and transformer_scale != TRANSFORMER_SCALE)
            or (dense_scale is not None and dense_scale != DENSE_SCALE)):
        raise ValueError("v3 scales are fixed: transformer 127 and dense 64 "
                         "(omit --transformer-scale and --dense-scale)")
    network = quantize_network(_v3_float_tensors(state, training["config"]))
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    staged: list[tuple[Path, Path]] = []
    try:
        net_fd, net_name = tempfile.mkstemp(prefix=f".{output.name}.", suffix=".tmp",
                                            dir=output.parent)
        os.close(net_fd)
        network_stage = Path(net_name)
        staged.append((network_stage, output))
        header = write_v3(network_stage, network, output_scale=output_scale)
        value = _manifest(checkpoint, output, header, metadata, training, network_stage)
        value["format"]["payload_order"] = list(V3_PAYLOAD_ORDER)
        value["architecture"] = {
            "feature_set": "HalfKAv2_hm",
            "feature_count": header.feature_count,
            "accumulator_size": header.accumulator_size,
            "hidden_size": header.hidden_size,
            "activation": "pairwise_clipped_relu_product",
            # Input, fc0, fc1 input (z), fc1, output; fc0 output 15 is the skip.
            "layers": [header.accumulator_size, FC0_OUTPUTS, FC1_INPUTS, FC1_OUTPUTS, 1],
            "output_buckets": header.output_buckets,
            "output_bucket_formula": OUTPUT_BUCKET_FORMULA,
        }
        manifest_fd, manifest_name = tempfile.mkstemp(
            prefix=f".{manifest.name}.", suffix=".tmp", dir=manifest.parent)
        os.close(manifest_fd)
        manifest_stage = Path(manifest_name)
        staged.append((manifest_stage, manifest))
        manifest_stage.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
        publish_artifacts(staged, manifest_last=manifest)
    finally:
        for stage, _ in staged:
            stage.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--transformer-scale", type=float,
                        help="v1/v2 transformer quantization step (required there; "
                             "v3 scales are fixed)")
    parser.add_argument("--dense-scale", type=float,
                        help="v1/v2 dense quantization step (required there)")
    parser.add_argument("--output-scale", type=float, required=True)
    args = parser.parse_args()
    export_checkpoint(
        args.checkpoint,
        args.output,
        args.manifest,
        transformer_scale=args.transformer_scale,
        dense_scale=args.dense_scale,
        output_scale=args.output_scale,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
