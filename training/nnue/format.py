"""Portable writer for the versioned NNUE v1 binary format."""

from __future__ import annotations

import math
import struct
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

MAGIC = b"CHNNUE01"
VERSION = 1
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
) -> None:
    if feature_count != FEATURE_COUNT:
        raise ValueError("feature_count does not match HalfKP v1")
    if not 1 <= accumulator_size <= 256:
        raise ValueError("accumulator_size does not match HalfKP v1")
    if not 1 <= hidden_size <= 32:
        raise ValueError("hidden_size does not match HalfKP v1")

    expected = {
        "white_bias": accumulator_size,
        "black_bias": accumulator_size,
        "white_transformer": feature_count * accumulator_size,
        "black_transformer": feature_count * accumulator_size,
        "linear1": hidden_size * accumulator_size * 2,
        "linear1_bias": hidden_size,
        "linear2": hidden_size * hidden_size,
        "linear2_bias": hidden_size,
        "output": hidden_size,
    }
    for name, size in expected.items():
        if name not in values or len(values[name]) != size:  # type: ignore[arg-type]
            raise ValueError(f"{name} has the wrong size")
    if "output_bias" not in values:
        raise ValueError("output_bias is missing")


def _expected_payload_size(
    feature_count: int, accumulator_size: int, hidden_size: int
) -> int:
    transformer_count = 2 * accumulator_size + 2 * feature_count * accumulator_size
    dense_count = (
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
) -> tuple[bytes, WeightFileHeader]:
    """Return v1 bytes and their independently useful header metadata."""
    transformer_scale = _positive_scale(transformer_scale, "transformer")
    dense_scale = _positive_scale(dense_scale, "dense")
    output_scale = _positive_scale(output_scale, "output")
    _validate_dimensions(
        feature_count, accumulator_size, hidden_size, values
    )

    payload = bytearray()
    for name in PAYLOAD_ORDER[:-1]:
        scale = transformer_scale if name in PAYLOAD_ORDER[:4] else dense_scale
        _append_values(payload, values[name], scale)  # type: ignore[arg-type]
    _append_values(payload, [float(values["output_bias"])], dense_scale)  # type: ignore[list-item]

    checksum = zlib.crc32(payload) & 0xFFFFFFFF
    header = struct.pack(
        "<8sHHIIHHBBHfffQIIQ",
        MAGIC,
        VERSION,
        HEADER_SIZE,
        FEATURE_LAYOUT_ID,
        feature_count,
        accumulator_size,
        hidden_size,
        QUANTIZATION_BITS,
        QUANTIZATION_BITS,
        0,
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
        version=VERSION,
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
) -> WeightFileHeader:
    data, header = encode_weight_file(
        values,
        feature_count=feature_count,
        accumulator_size=accumulator_size,
        hidden_size=hidden_size,
        transformer_scale=transformer_scale,
        dense_scale=dense_scale,
        output_scale=output_scale,
    )
    path.write_bytes(data)
    return header


def read_header(path: Path) -> WeightFileHeader:
    """Read and validate the complete v1 file, returning its header."""
    data = path.read_bytes()
    if len(data) < HEADER_SIZE:
        raise ValueError("truncated NNUE header")
    fields = struct.unpack("<8sHHIIHHBBHfffQIIQ", data[:HEADER_SIZE])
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
    )
    if header.magic != MAGIC:
        raise ValueError("bad NNUE magic")
    if header.version != VERSION or header.header_size != HEADER_SIZE:
        raise ValueError("unsupported NNUE format version or header size")
    if header.feature_layout_id != FEATURE_LAYOUT_ID:
        raise ValueError("unsupported NNUE feature layout")
    if header.transformer_bits != QUANTIZATION_BITS or header.dense_bits != QUANTIZATION_BITS:
        raise ValueError("unsupported NNUE quantization")
    if header.feature_count != FEATURE_COUNT:
        raise ValueError("NNUE feature count does not match HalfKP v1")
    if not 1 <= header.accumulator_size <= 256 or not 1 <= header.hidden_size <= 32:
        raise ValueError("NNUE dimensions do not match HalfKP v1")
    for name, value in (
        ("transformer", header.transformer_scale),
        ("dense", header.dense_scale),
        ("output", header.output_scale),
    ):
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError(f"invalid NNUE {name} scale")
    if header.payload_size != _expected_payload_size(
        header.feature_count, header.accumulator_size, header.hidden_size
    ):
        raise ValueError("NNUE payload size does not match dimensions")
    if len(data) != HEADER_SIZE + header.payload_size:
        raise ValueError("NNUE payload size does not match the file")
    payload = data[HEADER_SIZE:]
    if zlib.crc32(payload) & 0xFFFFFFFF != header.payload_crc32:
        raise ValueError("NNUE payload checksum failure")
    return header


def read_weight_file(
    path: Path,
) -> tuple[WeightFileHeader, dict[str, list[float] | float]]:
    """Read the validated v1 payload in its documented dequantized order."""
    header = read_header(path)
    payload = path.read_bytes()[HEADER_SIZE:]
    offset = 0

    def read_values(count: int, scale: float) -> list[float]:
        nonlocal offset
        values = [
            struct.unpack_from("<h", payload, offset + index * 2)[0] * scale
            for index in range(count)
        ]
        offset += count * 2
        return values

    transformer_count = header.feature_count * header.accumulator_size
    dense_input_count = header.hidden_size * header.accumulator_size * 2
    values: dict[str, list[float] | float] = {
        "white_bias": read_values(header.accumulator_size, header.transformer_scale),
        "black_bias": read_values(header.accumulator_size, header.transformer_scale),
        "white_transformer": read_values(transformer_count, header.transformer_scale),
        "black_transformer": read_values(transformer_count, header.transformer_scale),
        "linear1": read_values(dense_input_count, header.dense_scale),
        "linear1_bias": read_values(header.hidden_size, header.dense_scale),
        "linear2": read_values(
            header.hidden_size * header.hidden_size, header.dense_scale
        ),
        "linear2_bias": read_values(header.hidden_size, header.dense_scale),
        "output": read_values(header.hidden_size, header.dense_scale),
    }
    values["output_bias"] = read_values(1, header.dense_scale)[0]
    if offset != len(payload):
        raise ValueError("NNUE payload decoding did not consume all data")
    return header, values
