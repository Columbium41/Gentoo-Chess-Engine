"""NNUE weight format v3: quantization, writer, and validating reader.

The layout and quantization are ``docs/nnue-v3-format.md`` sections 4-5: a
64-byte header with the v1/v2 offsets (version 3, feature layout 2, 16-bit
transformer, 8-bit dense, scales 127 and 64, output buckets always set) and
the payload ``ft_bias`` int16 [L], ``ft_weight`` int16 [22528][L], then per
bucket ``fc0_bias`` int32 [16], ``fc0_weight`` int8 [16][L], ``fc1_bias``
int32 [32], ``fc1_weight`` int8 [32][30], ``fc2_bias`` int32 [1],
``fc2_weight`` int8 [1][32]. The payload checksum is CRC32, as in v1/v2.

Networks are held as a dict of NumPy integer arrays (``QUANTIZED_SHAPES``),
bucket-major for the dense tensors.
"""

from __future__ import annotations

import math
import os
import struct
import zlib
from pathlib import Path

import numpy as np

from .features_v3 import HALFKA_FEATURE_COUNT, HALFKA_FEATURE_LAYOUT_ID, MAX_ACTIVE_FEATURES
from .format import HEADER_SIZE, MAGIC, WeightFileHeader
from .model_v3 import (FC0_OUTPUTS, FC1_INPUTS, FC1_OUTPUTS, MAX_ACCUMULATOR_SIZE,
                       MIN_ACCUMULATOR_SIZE)
from .spec import MAX_OUTPUT_BUCKETS

V3_VERSION = 3
TRANSFORMER_BITS = 16
DENSE_BITS = 8
TRANSFORMER_SCALE = 127.0
DENSE_SCALE = 64.0
OUTPUT_DIVISOR = 8128  # TRANSFORMER_SCALE * DENSE_SCALE
INT8_LIMIT = 127
# The C++ loader rejects a dense bias outside [-2^28, 2^28].
BIAS_LIMIT = 1 << 28
V3_PAYLOAD_ORDER = ("ft_bias", "ft_weight", "fc0_bias", "fc0_weight", "fc1_bias",
                    "fc1_weight", "fc2_bias", "fc2_weight")
_HEADER = struct.Struct("<8sHHIIHHBBHfffQIIQ")
_BUCKET_TENSORS = (("fc0_bias", "<i4", (FC0_OUTPUTS,)),
                   ("fc0_weight", "i1", None),
                   ("fc1_bias", "<i4", (FC1_OUTPUTS,)),
                   ("fc1_weight", "i1", (FC1_OUTPUTS, FC1_INPUTS)),
                   ("fc2_bias", "<i4", (1,)),
                   ("fc2_weight", "i1", (1, FC1_OUTPUTS)))


def quantized_shapes(accumulator_size: int, buckets: int) -> dict[str, tuple[int, ...]]:
    shapes = {"ft_bias": (accumulator_size,),
              "ft_weight": (HALFKA_FEATURE_COUNT, accumulator_size)}
    for name, _, shape in _BUCKET_TENSORS:
        shapes[name] = (buckets, *(shape or (FC0_OUTPUTS, accumulator_size)))
    return shapes


def payload_size(accumulator_size: int, buckets: int) -> int:
    transformer = 2 * accumulator_size * (1 + HALFKA_FEATURE_COUNT)
    per_bucket = (4 * FC0_OUTPUTS + FC0_OUTPUTS * accumulator_size + 4 * FC1_OUTPUTS
                  + FC1_OUTPUTS * FC1_INPUTS + 4 + FC1_OUTPUTS)
    return transformer + buckets * per_bucket


def round_half_away(values) -> np.ndarray:
    """Round to the nearest integer, halves away from zero (float64 math)."""
    values = np.asarray(values, dtype=np.float64)
    return np.sign(values) * np.floor(np.abs(values) + 0.5)


def accumulator_bound(ft_bias, ft_weight) -> np.ndarray:
    """Per column ``|bias| + sum of the 32 largest |weight|``: the int16 worst case."""
    magnitudes = np.abs(np.asarray(ft_weight, dtype=np.int32))
    top = np.partition(magnitudes, magnitudes.shape[0] - MAX_ACTIVE_FEATURES,
                       axis=0)[-MAX_ACTIVE_FEATURES:]
    return np.abs(np.asarray(ft_bias, dtype=np.int64)) + top.sum(axis=0, dtype=np.int64)


def check_accumulator_bound(ft_bias, ft_weight) -> None:
    bound = accumulator_bound(ft_bias, ft_weight)
    worst = int(bound.max())
    if worst > 32767:
        column = int(bound.argmax())
        raise ValueError(f"v3 accumulator can overflow int16: column {column} has "
                         f"|bias| + 32 largest |weight| = {worst} > 32767")


def _fits(values: np.ndarray, low: int, high: int, name: str) -> None:
    if values.size and (values.min() < low or values.max() > high):
        raise ValueError(f"v3 {name} does not fit [{low}, {high}]")


def quantize_network(floats) -> dict[str, np.ndarray]:
    """Quantize float tensors (``quantized_shapes`` keys, any float dtype).

    FT weights and bias: ``round(v * 127)`` int16 (out of range is an error).
    fc weights: ``round(v * 64)`` clamped to [-127, 127] int8. fc biases:
    ``round(v * 8128)`` int32 within [-2^28, 2^28]. Refuses a network whose accumulators could
    overflow int16 (``check_accumulator_bound``).
    """
    quantized = {}
    for name, value in floats.items():
        value = np.asarray(value, dtype=np.float32)
        if not np.isfinite(value).all():
            raise ValueError(f"v3 {name} contains a non-finite value")
        if name.startswith("ft_"):
            rounded = round_half_away(value.astype(np.float64) * TRANSFORMER_SCALE)
            _fits(rounded, -32768, 32767, name)
            quantized[name] = rounded.astype(np.int16)
        elif name.endswith("_weight"):
            rounded = round_half_away(value.astype(np.float64) * DENSE_SCALE)
            quantized[name] = np.clip(rounded, -INT8_LIMIT, INT8_LIMIT).astype(np.int8)
        else:
            rounded = round_half_away(value.astype(np.float64) * OUTPUT_DIVISOR)
            _fits(rounded, -BIAS_LIMIT, BIAS_LIMIT, name)
            quantized[name] = rounded.astype(np.int32)
    check_accumulator_bound(quantized["ft_bias"], quantized["ft_weight"])
    return quantized


def _validate_quantized(network, accumulator_size: int, buckets: int) -> None:
    expected = quantized_shapes(accumulator_size, buckets)
    if set(network) != set(expected):
        raise ValueError("v3 network tensors do not match the format")
    for name, shape in expected.items():
        if tuple(network[name].shape) != shape:
            raise ValueError(f"v3 {name} has shape {tuple(network[name].shape)}, "
                             f"expected {shape}")
    for name in ("fc0_weight", "fc1_weight", "fc2_weight"):
        _fits(np.asarray(network[name]), -INT8_LIMIT, INT8_LIMIT, name)
    for name in ("fc0_bias", "fc1_bias", "fc2_bias"):
        _fits(np.asarray(network[name], dtype=np.int64), -BIAS_LIMIT, BIAS_LIMIT, name)


def _validate_dimensions(accumulator_size: int, buckets: int) -> None:
    if (accumulator_size % 2 or
            not MIN_ACCUMULATOR_SIZE <= accumulator_size <= MAX_ACCUMULATOR_SIZE):
        raise ValueError("v3 accumulator width must be even and in "
                         f"[{MIN_ACCUMULATOR_SIZE}, {MAX_ACCUMULATOR_SIZE}]")
    if not 1 <= buckets <= MAX_OUTPUT_BUCKETS:
        raise ValueError(f"v3 output buckets must be in [1, {MAX_OUTPUT_BUCKETS}]")


def encode_v3(network, *, output_scale: float) -> tuple[bytes, WeightFileHeader]:
    """Return the v3 file bytes and header for a quantized network."""
    accumulator_size = int(network["ft_bias"].shape[0])
    buckets = int(network["fc2_bias"].shape[0])
    _validate_dimensions(accumulator_size, buckets)
    _validate_quantized(network, accumulator_size, buckets)
    check_accumulator_bound(network["ft_bias"], network["ft_weight"])
    output_scale = struct.unpack("<f", struct.pack("<f", float(output_scale)))[0]
    if not math.isfinite(output_scale) or output_scale <= 0:
        raise ValueError("output scale must be finite and positive")
    parts = [np.asarray(network["ft_bias"], dtype="<i2").tobytes(),
             np.asarray(network["ft_weight"], dtype="<i2").tobytes()]
    for bucket in range(buckets):
        for name, dtype, _ in _BUCKET_TENSORS:
            parts.append(np.asarray(network[name][bucket], dtype=dtype).tobytes())
    payload = b"".join(parts)
    if len(payload) != payload_size(accumulator_size, buckets):
        raise AssertionError("v3 payload size mismatch")
    checksum = zlib.crc32(payload) & 0xFFFFFFFF
    header = WeightFileHeader(
        magic=MAGIC, version=V3_VERSION, header_size=HEADER_SIZE,
        feature_layout_id=HALFKA_FEATURE_LAYOUT_ID, feature_count=HALFKA_FEATURE_COUNT,
        accumulator_size=accumulator_size, hidden_size=FC1_OUTPUTS,
        transformer_bits=TRANSFORMER_BITS, dense_bits=DENSE_BITS,
        transformer_scale=TRANSFORMER_SCALE, dense_scale=DENSE_SCALE,
        output_scale=output_scale, payload_size=len(payload), payload_crc32=checksum,
        output_buckets=buckets)
    raw = _HEADER.pack(MAGIC, V3_VERSION, HEADER_SIZE, HALFKA_FEATURE_LAYOUT_ID,
                       HALFKA_FEATURE_COUNT, accumulator_size, FC1_OUTPUTS, TRANSFORMER_BITS,
                       DENSE_BITS, buckets, TRANSFORMER_SCALE, DENSE_SCALE, output_scale,
                       len(payload), checksum, 0, 0)
    return raw + payload, header


def write_v3(path: Path, network, *, output_scale: float) -> WeightFileHeader:
    data, header = encode_v3(network, output_scale=output_scale)
    Path(path).write_bytes(data)
    return header


def file_version(path: Path) -> int | None:
    """The header's version field, or None when the file has no NNUE magic."""
    with Path(path).open("rb") as handle:
        start = handle.read(10)
    if len(start) < 10 or start[:8] != MAGIC:
        return None
    return struct.unpack("<H", start[8:10])[0]


def _parse_header(raw: bytes, file_size: int) -> WeightFileHeader:
    if len(raw) < HEADER_SIZE:
        raise ValueError("truncated NNUE header")
    fields = _HEADER.unpack(raw[:HEADER_SIZE])
    header = WeightFileHeader(
        magic=fields[0], version=fields[1], header_size=fields[2],
        feature_layout_id=fields[3], feature_count=fields[4], accumulator_size=fields[5],
        hidden_size=fields[6], transformer_bits=fields[7], dense_bits=fields[8],
        transformer_scale=fields[10], dense_scale=fields[11], output_scale=fields[12],
        payload_size=fields[13], payload_crc32=fields[14], output_buckets=fields[9])
    if header.magic != MAGIC:
        raise ValueError("bad NNUE magic")
    if header.version != V3_VERSION or header.header_size != HEADER_SIZE:
        raise ValueError("not an NNUE v3 file")
    if fields[15] or fields[16]:
        raise ValueError("NNUE v3 reserved header bytes must be zero")
    if (header.feature_layout_id != HALFKA_FEATURE_LAYOUT_ID
            or header.feature_count != HALFKA_FEATURE_COUNT):
        raise ValueError("unsupported NNUE v3 feature layout")
    if header.transformer_bits != TRANSFORMER_BITS or header.dense_bits != DENSE_BITS:
        raise ValueError("unsupported NNUE v3 quantization")
    if header.hidden_size != FC1_OUTPUTS:
        raise ValueError("NNUE v3 hidden size must be 32")
    _validate_dimensions(header.accumulator_size, header.output_buckets)
    if (header.transformer_scale != TRANSFORMER_SCALE or header.dense_scale != DENSE_SCALE):
        raise ValueError("NNUE v3 scales must be 127 and 64")
    if not math.isfinite(header.output_scale) or header.output_scale <= 0:
        raise ValueError("invalid NNUE output scale")
    expected = payload_size(header.accumulator_size, header.output_buckets)
    if header.payload_size != expected or file_size != HEADER_SIZE + expected:
        raise ValueError("NNUE v3 payload size does not match dimensions or the file")
    return header


def read_v3(path: Path) -> tuple[WeightFileHeader, dict[str, np.ndarray]]:
    """Read and validate a v3 file; return its header and integer tensors."""
    path = Path(path)
    with path.open("rb") as handle:
        file_size = os.fstat(handle.fileno()).st_size
        header = _parse_header(handle.read(HEADER_SIZE), file_size)
        payload = handle.read()
    if zlib.crc32(payload) & 0xFFFFFFFF != header.payload_crc32:
        raise ValueError("NNUE payload checksum failure")
    width, buckets = header.accumulator_size, header.output_buckets
    shapes = quantized_shapes(width, buckets)
    network: dict[str, np.ndarray] = {}
    offset = 0

    def take(dtype: str, shape) -> np.ndarray:
        nonlocal offset
        count = int(np.prod(shape))
        array = np.frombuffer(payload, dtype=dtype, count=count, offset=offset)
        offset += count * array.itemsize
        return array.reshape(shape)

    network["ft_bias"] = take("<i2", shapes["ft_bias"]).astype(np.int16)
    network["ft_weight"] = take("<i2", shapes["ft_weight"]).astype(np.int16)
    per_bucket = {name: [] for name, _, _ in _BUCKET_TENSORS}
    for _ in range(buckets):
        for name, dtype, _ in _BUCKET_TENSORS:
            per_bucket[name].append(take(dtype, shapes[name][1:]))
    for name, dtype, _ in _BUCKET_TENSORS:
        network[name] = np.stack(per_bucket[name]).astype(np.dtype(dtype).newbyteorder("="))
    if offset != len(payload):
        raise ValueError("NNUE v3 payload decoding did not consume all data")
    _validate_quantized(network, width, buckets)
    check_accumulator_bound(network["ft_bias"], network["ft_weight"])
    return header, network


def validate_runtime_load(path: Path) -> WeightFileHeader:
    """Return the header only if the file is a valid v3 network."""
    header, _ = read_v3(path)
    return header


def random_network(seed: int, accumulator_size: int, buckets: int) -> dict[str, np.ndarray]:
    """A seeded random valid v3 network that exercises every clamp.

    Accumulators land on both sides of [0, 127], fc0 outputs on both sides of
    [0, 8128], and fc1 sums on both sides of the clipped range.
    """
    _validate_dimensions(accumulator_size, buckets)
    rng = np.random.default_rng(seed)
    shapes = quantized_shapes(accumulator_size, buckets)
    network = {
        "ft_bias": rng.integers(-64, 192, shapes["ft_bias"]).astype(np.int16),
        "ft_weight": rng.integers(-40, 41, shapes["ft_weight"]).astype(np.int16),
        "fc0_weight": rng.integers(-127, 128, shapes["fc0_weight"]).astype(np.int8),
        "fc1_weight": rng.integers(-127, 128, shapes["fc1_weight"]).astype(np.int8),
        "fc2_weight": rng.integers(-127, 128, shapes["fc2_weight"]).astype(np.int8),
        "fc1_bias": rng.integers(-20_000, 20_000, shapes["fc1_bias"]).astype(np.int32),
        "fc2_bias": rng.integers(-50_000, 50_000, shapes["fc2_bias"]).astype(np.int32),
    }
    # fc0 sums of random weights over x in [0, 126] spread like
    # 50 * sqrt(L) * 127; scale the bias so h covers the [0, 8128] window.
    spread = int(20 * 127 * math.sqrt(accumulator_size))
    network["fc0_bias"] = rng.integers(-spread, spread, shapes["fc0_bias"]).astype(np.int32)
    check_accumulator_bound(network["ft_bias"], network["ft_weight"])
    return network


def write_random_v3(path: Path, seed: int, accumulator_size: int, buckets: int, *,
                    output_scale: float = 100.0) -> WeightFileHeader:
    """Write a seeded random valid v3 network (for parity tests)."""
    return write_v3(path, random_network(seed, accumulator_size, buckets),
                    output_scale=output_scale)


__all__ = ["DENSE_SCALE", "OUTPUT_DIVISOR", "TRANSFORMER_SCALE", "V3_PAYLOAD_ORDER",
           "V3_VERSION", "accumulator_bound", "check_accumulator_bound", "encode_v3",
           "file_version", "payload_size", "quantize_network", "quantized_shapes",
           "random_network", "read_v3", "round_half_away", "validate_runtime_load",
           "write_random_v3", "write_v3"]
