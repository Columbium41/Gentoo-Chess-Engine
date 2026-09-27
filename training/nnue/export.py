"""Export a trained HalfKP checkpoint to the C++ NNUE v1 format."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .format import (
    FEATURE_LAYOUT_ID,
    PAYLOAD_ORDER,
    WeightFileHeader,
    write_weight_file,
)
from .network_manifest import NETWORK_MANIFEST_KIND, NETWORK_MANIFEST_VERSION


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


def _normalise_state_dict(state: Mapping[str, Any]) -> dict[str, Any]:
    normalised = {}
    for key, value in state.items():
        name = str(key)
        while name.startswith("module."):
            name = name[7:]
        normalised[name] = value
    missing = [key for key in _STATE_KEYS if key not in normalised]
    if missing:
        raise ValueError("checkpoint is missing: " + ", ".join(missing))
    return normalised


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
    return _normalise_state_dict(state), metadata


def _reference(value: Any, base: Path) -> dict[str, str | None] | None:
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
    actual_hash = _sha256(path) if path.is_file() else None
    if given_hash is not None:
        if (not isinstance(given_hash, str) or len(given_hash) != 64 or
                any(char not in "0123456789abcdefABCDEF" for char in given_hash)):
            raise ValueError("manifest reference has an invalid SHA-256")
        if actual_hash is not None and actual_hash != given_hash.lower():
            raise ValueError("manifest reference SHA-256 does not match file")
    return {
        "path": str(raw_path),
        "sha256": given_hash.lower() if given_hash is not None else actual_hash,
    }


def _training_metadata(
    metadata: Mapping[str, Any], base: Path
) -> dict[str, Any]:
    config = metadata.get("training_config")
    if not isinstance(config, Mapping):
        raise ValueError("checkpoint is missing training config")
    config = dict(config)
    config_hash = _sha256_json(config)

    dataset = _reference(metadata.get("dataset_manifest"), base)
    dataset_hash = metadata.get("dataset_manifest_sha256")
    if dataset_hash is None and dataset is not None:
        dataset_hash = dataset["sha256"]
    if (not isinstance(dataset_hash, str) or len(dataset_hash) != 64 or
            any(char not in "0123456789abcdefABCDEF" for char in dataset_hash)):
        raise ValueError("checkpoint is missing dataset manifest SHA-256")
    dataset_hash = dataset_hash.lower()
    if (dataset is not None and dataset["sha256"] is not None and
            dataset["sha256"] != dataset_hash):
        raise ValueError("checkpoint dataset manifest hashes do not match")
    return {
        "config": config,
        "config_sha256": config_hash,
        "dataset_manifest": dataset,
        "dataset_manifest_sha256": dataset_hash,
    }


def _manifest(
    checkpoint: Path,
    output: Path,
    header: WeightFileHeader,
    metadata: Mapping[str, Any],
    training: Mapping[str, Any],
) -> dict[str, Any]:
    config = metadata.get("config_manifest")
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
    return {
        "manifest_version": NETWORK_MANIFEST_VERSION,
        "kind": NETWORK_MANIFEST_KIND,
        "format": {
            "magic": header.magic.decode("ascii"),
            "version": header.version,
            "header_size": header.header_size,
            "payload_order": list(PAYLOAD_ORDER),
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
            "teacher_target_scale": 1.0 / header.output_scale,
            "teacher_target_units": "normalized_evaluator_units",
            "runtime_rounding": "half_away_from_zero",
            "uci_cp_conversion": "none",
        },
        "checkpoint": {
            "path": str(checkpoint.resolve()),
            "sha256": _sha256(checkpoint),
        },
        "dataset_manifest": training["dataset_manifest"],
        "config_manifest": _reference(config, checkpoint.parent),
        "training": {
            "config": training["config"],
            "config_sha256": training["config_sha256"],
            "dataset_manifest_sha256": training["dataset_manifest_sha256"],
        },
        "network": {
            "path": str(output.resolve()),
            "sha256": _sha256(output),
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
    transformer_scale: float,
    dense_scale: float,
    output_scale: float,
) -> None:
    """Export a checkpoint and write its stable, score-unit manifest."""
    checkpoint = Path(checkpoint)
    output = Path(output)
    manifest = Path(manifest)
    state, metadata = _load_checkpoint(checkpoint)
    training = _training_metadata(metadata, checkpoint.parent)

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
    hidden_size = linear1_shape[0]
    if linear1_shape[1] != accumulator_size * 2:
        raise ValueError("linear1 input width does not match the accumulators")
    if linear2_shape != (hidden_size, hidden_size):
        raise ValueError("linear2 dimensions do not match linear1")
    if output_shape != (1, hidden_size):
        raise ValueError("output dimensions do not match linear2")
    expected_shapes = {
        "white_bias": (accumulator_size,),
        "black_bias": (accumulator_size,),
        "black_transformer.weight": transformer_shape,
        "linear1.bias": (hidden_size,),
        "linear2.bias": (hidden_size,),
        "output.bias": (1,),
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
        "output_bias": _flatten(state["output.bias"])[0],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    header = write_weight_file(
        output,
        values,
        feature_count=feature_count,
        accumulator_size=accumulator_size,
        hidden_size=hidden_size,
        transformer_scale=transformer_scale,
        dense_scale=dense_scale,
        output_scale=output_scale,
    )
    manifest.parent.mkdir(parents=True, exist_ok=True)
    manifest.write_text(
        json.dumps(_manifest(checkpoint, output, header, metadata, training), indent=2)
        + "\n",
        encoding="utf-8",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--transformer-scale", type=float, required=True)
    parser.add_argument("--dense-scale", type=float, required=True)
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
