"""Portable writer for the versioned NNUE v1 and v2 binary formats.

v2 adds output buckets: the header is the v1 layout with version 2 and the
bucket count (2 to ``MAX_OUTPUT_BUCKETS``) in the u16 at byte offset 26,
which is reserved and zero in v1. The payload order is unchanged; every dense
tensor (``linear1`` through ``output``) holds one copy per bucket,
bucket-major, and ``output_bias`` is one value per bucket. A single-bucket
network is always written as v1, byte-identical to before.
"""

from __future__ import annotations

import math
import os
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

from .spec import MAX_ACCUMULATOR_SIZE, MAX_HIDDEN_SIZE, MAX_OUTPUT_BUCKETS

MAGIC = b"CHNNUE01"
VERSION = 1
BUCKETED_VERSION = 2
HEADER_SIZE = 64
FEATURE_LAYOUT_ID = 1
FEATURE_COUNT = 40960
QUANTIZATION_BITS = 16
PAYLOAD_ORDER = (
    "white_bias",
    "black_bias",
    "white_transformer",
    "black_transformer",
    "linear1",
    "linear1_bias",
    "linear2",
    "linear2_bias",
    "output",
    "output_bias",
)


@dataclass(frozen=True)
class WeightFileHeader:
    magic: bytes
    version: int
    header_size: int
    feature_layout_id: int
    feature_count: int
    accumulator_size: int
    hidden_size: int
    transformer_bits: int
    dense_bits: int
    transformer_scale: float
    dense_scale: float
    output_scale: float
    payload_size: int
    payload_crc32: int
    # 1 for v1 files.
    output_buckets: int = 1


def _float32(value: float) -> float:
    return struct.unpack("<f", struct.pack("<f", float(value)))[0]


def _positive_scale(value: float, name: str) -> float:
    value = _float32(value)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} scale must be finite and positive")
    return value


def quantize(value: float, scale: float) -> int:
    """Quantize like C++ ``std::lround`` with a signed int16 range."""
    value = _float32(value)
    scale = _positive_scale(scale, "quantization")
    scaled = float(value) / float(scale)
    if not math.isfinite(scaled) or scaled < -32768.0 or scaled > 32767.0:
        raise ValueError("NNUE value does not fit int16")
    rounded = math.floor(scaled + 0.5) if scaled >= 0.0 else math.ceil(scaled - 0.5)
    if rounded < -32768 or rounded > 32767:
        raise ValueError("NNUE value does not fit int16")
    return int(rounded)


def _validate_dimensions(
    feature_count: int,
    accumulator_size: int,
    hidden_size: int,
    values: Mapping[str, Sequence[float] | float],
    output_buckets: int = 1,
) -> None:
    if feature_count != FEATURE_COUNT:
        raise ValueError("feature_count does not match HalfKP v1")
    if not 1 <= accumulator_size <= MAX_ACCUMULATOR_SIZE:
        raise ValueError("accumulator_size does not match HalfKP v1")
    if not 1 <= hidden_size <= MAX_HIDDEN_SIZE:
        raise ValueError("hidden_size does not match HalfKP v1")
    if (isinstance(output_buckets, bool) or not isinstance(output_buckets, int)
            or not 1 <= output_buckets <= MAX_OUTPUT_BUCKETS):
        raise ValueError(f"output_buckets must be in [1, {MAX_OUTPUT_BUCKETS}]")

    buckets = output_buckets
    expected = {
        "white_bias": accumulator_size,
        "black_bias": accumulator_size,
        "white_transformer": feature_count * accumulator_size,
        "black_transformer": feature_count * accumulator_size,
        "linear1": buckets * hidden_size * accumulator_size * 2,
        "linear1_bias": buckets * hidden_size,
        "linear2": buckets * hidden_size * hidden_size,
        "linear2_bias": buckets * hidden_size,
        "output": buckets * hidden_size,
    }
    for name, size in expected.items():
        if name not in values or len(values[name]) != size:  # type: ignore[arg-type]
            raise ValueError(f"{name} has the wrong size")
    if "output_bias" not in values:
        raise ValueError("output_bias is missing")
    if buckets > 1 and (isinstance(values["output_bias"], (int, float))
                        or len(values["output_bias"]) != buckets):  # type: ignore[arg-type]
        raise ValueError("output_bias needs one value per output bucket")


def _expected_payload_size(
    feature_count: int, accumulator_size: int, hidden_size: int, output_buckets: int = 1
) -> int:
    transformer_count = 2 * accumulator_size + 2 * feature_count * accumulator_size
    dense_count = output_buckets * (
        hidden_size * accumulator_size * 2
        + hidden_size
        + hidden_size * hidden_size
        + hidden_size
        + hidden_size
        + 1
    )
    return 2 * (transformer_count + dense_count)


def _append_values(payload: bytearray, values: Sequence[float], scale: float) -> None:
    for value in values:
        payload.extend(struct.pack("<h", quantize(value, scale)))


def encode_weight_file(
    values: Mapping[str, Sequence[float] | float],
    *,
    feature_count: int,
    accumulator_size: int,
    hidden_size: int,
    transformer_scale: float,
    dense_scale: float,
    output_scale: float,
    output_buckets: int = 1,
) -> tuple[bytes, WeightFileHeader]:
    """Return v1 (one bucket) or v2 bytes and their header metadata."""
    transformer_scale = _positive_scale(transformer_scale, "transformer")
    dense_scale = _positive_scale(dense_scale, "dense")
    output_scale = _positive_scale(output_scale, "output")
    _validate_dimensions(
        feature_count, accumulator_size, hidden_size, values, output_buckets
    )
    bucketed = output_buckets > 1
    version = BUCKETED_VERSION if bucketed else VERSION

    payload = bytearray()
    for name in PAYLOAD_ORDER[:-1]:
        scale = transformer_scale if name in PAYLOAD_ORDER[:4] else dense_scale
        _append_values(payload, values[name], scale)  # type: ignore[arg-type]
    output_bias = (list(values["output_bias"]) if bucketed  # type: ignore[arg-type]
                   else [float(values["output_bias"])])  # type: ignore[arg-type]
    _append_values(payload, output_bias, dense_scale)

    checksum = zlib.crc32(payload) & 0xFFFFFFFF
    header = struct.pack(
        "<8sHHIIHHBBHfffQIIQ",
        MAGIC,
        version,
        HEADER_SIZE,
        FEATURE_LAYOUT_ID,
        feature_count,
        accumulator_size,
        hidden_size,
        QUANTIZATION_BITS,
        QUANTIZATION_BITS,
        output_buckets if bucketed else 0,
        transformer_scale,
        dense_scale,
        output_scale,
        len(payload),
        checksum,
        0,
        0,
    )
    return header + payload, WeightFileHeader(
        magic=MAGIC,
        version=version,
        header_size=HEADER_SIZE,
        feature_layout_id=FEATURE_LAYOUT_ID,
        feature_count=feature_count,
        accumulator_size=accumulator_size,
        hidden_size=hidden_size,
        transformer_bits=QUANTIZATION_BITS,
        dense_bits=QUANTIZATION_BITS,
        transformer_scale=transformer_scale,
        dense_scale=dense_scale,
        output_scale=output_scale,
        payload_size=len(payload),
        payload_crc32=checksum,
        output_buckets=output_buckets,
    )


def write_weight_file(
    path: Path,
    values: Mapping[str, Sequence[float] | float],
    *,
    feature_count: int,
    accumulator_size: int,
    hidden_size: int,
    transformer_scale: float,
    dense_scale: float,
    output_scale: float,
    output_buckets: int = 1,
) -> WeightFileHeader:
    data, header = encode_weight_file(
        values,
        feature_count=feature_count,
        accumulator_size=accumulator_size,
        hidden_size=hidden_size,
        transformer_scale=transformer_scale,
        dense_scale=dense_scale,
        output_scale=output_scale,
        output_buckets=output_buckets,
    )
    path.write_bytes(data)
    return header


def _parse_header(path: Path, header_bytes: bytes, file_size: int) -> WeightFileHeader:
    """Validate the fixed header and the actual file size without reading the payload."""
    if len(header_bytes) < HEADER_SIZE:
        raise ValueError("truncated NNUE header")
    fields = struct.unpack("<8sHHIIHHBBHfffQIIQ", header_bytes[:HEADER_SIZE])
    header = WeightFileHeader(
        magic=fields[0],
        version=fields[1],
        header_size=fields[2],
        feature_layout_id=fields[3],
        feature_count=fields[4],
        accumulator_size=fields[5],
        hidden_size=fields[6],
        transformer_bits=fields[7],
        dense_bits=fields[8],
        transformer_scale=fields[10],
        dense_scale=fields[11],
        output_scale=fields[12],
        payload_size=fields[13],
        payload_crc32=fields[14],
        # Reserved (and ignored) in v1, as in the C++ loader.
        output_buckets=fields[9] if fields[1] == BUCKETED_VERSION else 1,
    )
    if header.magic != MAGIC:
        raise ValueError("bad NNUE magic")
    if (header.version not in (VERSION, BUCKETED_VERSION)
            or header.header_size != HEADER_SIZE):
        raise ValueError("unsupported NNUE format version or header size")
    if (header.version == BUCKETED_VERSION
            and not 2 <= header.output_buckets <= MAX_OUTPUT_BUCKETS):
        raise ValueError("unsupported NNUE format version 2 output bucket count")
    if header.feature_layout_id != FEATURE_LAYOUT_ID:
        raise ValueError("unsupported NNUE feature layout")
    if header.transformer_bits != QUANTIZATION_BITS or header.dense_bits != QUANTIZATION_BITS:
        raise ValueError("unsupported NNUE quantization")
    if header.feature_count != FEATURE_COUNT:
        raise ValueError("NNUE feature count does not match HalfKP v1")
    if (not 1 <= header.accumulator_size <= MAX_ACCUMULATOR_SIZE
            or not 1 <= header.hidden_size <= MAX_HIDDEN_SIZE):
        raise ValueError("NNUE dimensions do not match HalfKP v1")
    for name, value in (
        ("transformer", header.transformer_scale),
        ("dense", header.dense_scale),
        ("output", header.output_scale),
    ):
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"invalid NNUE {name} scale")
    expected = _expected_payload_size(
        header.feature_count, header.accumulator_size, header.hidden_size,
        header.output_buckets,
    )
    if header.payload_size != expected:
        raise ValueError("NNUE payload size does not match dimensions")
    if file_size < HEADER_SIZE + expected:
        raise ValueError("NNUE payload size does not match the file: truncated payload")
    if file_size > HEADER_SIZE + expected:
        raise ValueError("NNUE payload size does not match the file: unexpected trailing data")
    return header


def _open_validated(path: Path):
    """Open the file, validate header and size, and return (handle, header)."""
    handle = Path(path).open("rb")
    try:
        file_size = os.fstat(handle.fileno()).st_size
        header = _parse_header(path, handle.read(HEADER_SIZE), file_size)
    except BaseException:
        handle.close()
        raise
    return handle, header


def _checked_crc(handle, header: WeightFileHeader) -> None:
    crc = 0
    remaining = header.payload_size
    while remaining:
        chunk = handle.read(min(remaining, 1 << 20))
        if not chunk:
            raise ValueError("NNUE payload size does not match the file: truncated payload")
        crc = zlib.crc32(chunk, crc)
        remaining -= len(chunk)
    if crc & 0xFFFFFFFF != header.payload_crc32:
        raise ValueError("NNUE payload checksum failure")


def read_header(path: Path) -> WeightFileHeader:
    """Validate the v1/v2 header, exact file size and CRC with bounded memory."""
    handle, header = _open_validated(path)
    with handle:
        _checked_crc(handle, header)
    return header


def read_weight_file(
    path: Path,
) -> tuple[WeightFileHeader, dict[str, list[float] | float]]:
    """Read the validated v1/v2 payload, dequantized with C++ float32 semantics.

    For v2, the dense entries hold every bucket (bucket-major) and
    ``output_bias`` is a list with one value per bucket; for v1 it is a float.

    Raises ValueError when any decoded value is not finite as float32, which is
    exactly when the C++ loader rejects the file.
    """
    import numpy as np

    handle, header = _open_validated(path)
    with handle:
        payload = handle.read(header.payload_size + 1)
    if len(payload) != header.payload_size:
        raise ValueError("NNUE payload size does not match the file")
    if zlib.crc32(payload) & 0xFFFFFFFF != header.payload_crc32:
        raise ValueError("NNUE payload checksum failure")
    raw = np.frombuffer(payload, dtype="<i2")
    offset = 0

    def read_values(name: str, count: int, scale: float) -> np.ndarray:
        nonlocal offset
        with np.errstate(over="ignore", invalid="ignore"):
            decoded = raw[offset:offset + count].astype(np.float32) * np.float32(scale)
        offset += count
        if not np.isfinite(decoded).all():
            raise ValueError(
                f"NNUE decoded {name} is not finite as float32 (scale overflow)"
            )
        return decoded

    transformer_count = header.feature_count * header.accumulator_size
    buckets = header.output_buckets
    hidden = buckets * header.hidden_size
    dense_input_count = hidden * header.accumulator_size * 2
    ts, ds = header.transformer_scale, header.dense_scale
    values: dict[str, list[float] | float] = {}
    for name, count, scale in (
        ("white_bias", header.accumulator_size, ts),
        ("black_bias", header.accumulator_size, ts),
        ("white_transformer", transformer_count, ts),
        ("black_transformer", transformer_count, ts),
        ("linear1", dense_input_count, ds),
        ("linear1_bias", hidden, ds),
        ("linear2", hidden * header.hidden_size, ds),
        ("linear2_bias", hidden, ds),
        ("output", hidden, ds),
    ):
        values[name] = read_values(name, count, scale).tolist()
    if buckets == 1:
        values["output_bias"] = float(read_values("output_bias", 1, ds)[0])
    else:
        values["output_bias"] = read_values("output_bias", buckets, ds).tolist()
    if offset != len(raw):
        raise ValueError("NNUE payload decoding did not consume all data")
    return header, values


def validate_runtime_load(path: Path) -> WeightFileHeader:
    """Return the header only if the C++ loader would accept the file."""
    header, _ = read_weight_file(path)
    return header
