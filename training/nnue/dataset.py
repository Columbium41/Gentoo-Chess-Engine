"""Streaming binary dataset format for Phase 6 NNUE positions."""

from __future__ import annotations

import math
import operator
import struct
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

from .format import FEATURE_LAYOUT_ID


DATASET_MAGIC = b"NND1"
DATASET_VERSION = 1
DATASET_FEATURE_LAYOUT_ID = FEATURE_LAYOUT_ID
_HEADER = struct.Struct("<4sHHIQ")
_RECORD = struct.Struct("<Q64sBBbIfB")
DATASET_HEADER_SIZE = _HEADER.size
DATASET_RECORD_SIZE = _RECORD.size


@dataclass(frozen=True)
class PositionRecord:
    zobrist: int
    board: bytes
    side_to_move: int
    castling_rights: int
    en_passant_square: int
    ply: int
    target: float
    source: int


def _integer(value: object, name: str, minimum: int, maximum: int) -> None:
    try:
        value = operator.index(value)
    except TypeError as error:
        raise ValueError(f"{name} must be an integer") from error
    if not minimum <= value <= maximum:
        raise ValueError(f"{name} must be in [{minimum}, {maximum}]")


def _validate_record(record: PositionRecord) -> None:
    if not isinstance(record, PositionRecord):
        raise ValueError("dataset records must be PositionRecord instances")
    if not isinstance(record.board, bytes) or len(record.board) != 64:
        raise ValueError("board must contain exactly 64 bytes")
    _integer(record.zobrist, "zobrist", 0, (1 << 64) - 1)
    _integer(record.side_to_move, "side_to_move", 0, 1)
    _integer(record.castling_rights, "castling_rights", 0, 0b1111)
    _integer(record.en_passant_square, "en_passant_square", -1, 63)
    _integer(record.ply, "ply", 0, (1 << 32) - 1)
    _integer(record.source, "source", 0, 255)
    try:
        target = float(record.target)
    except (TypeError, ValueError) as error:
        raise ValueError("target must be a finite float in [-1, 1]") from error
    if not math.isfinite(target) or not -1.0 <= target <= 1.0:
        raise ValueError("target must be a finite float in [-1, 1]")


def _pack_record(record: PositionRecord) -> bytes:
    _validate_record(record)
    return _RECORD.pack(
        record.zobrist,
        record.board,
        record.side_to_move,
        record.castling_rights,
        record.en_passant_square,
        record.ply,
        record.target,
        record.source,
    )


def _unpack_record(data: bytes) -> PositionRecord:
    if len(data) != DATASET_RECORD_SIZE:
        raise ValueError("truncated dataset record")
    record = PositionRecord(*_RECORD.unpack(data))
    _validate_record(record)
    return record


def write_dataset(path: Path, records: Iterable[PositionRecord]) -> int:
    """Write records incrementally and return the number written."""
    path = Path(path)
    seen: set[int] = set()
    count = 0
    with path.open("w+b") as output:
        output.write(
            _HEADER.pack(
                DATASET_MAGIC,
                DATASET_VERSION,
                DATASET_FEATURE_LAYOUT_ID,
                DATASET_RECORD_SIZE,
                0,
            )
        )
        for record in records:
            packed = _pack_record(record)
            key = operator.index(record.zobrist)
            if key in seen:
                raise ValueError(f"duplicate zobrist key: {key}")
            output.write(packed)
            seen.add(key)
            count += 1

        output.seek(0)
        output.write(
            _HEADER.pack(
                DATASET_MAGIC,
                DATASET_VERSION,
                DATASET_FEATURE_LAYOUT_ID,
                DATASET_RECORD_SIZE,
                count,
            )
        )
    return count


def read_dataset(path: Path) -> Iterator[PositionRecord]:
    """Yield validated records without loading the dataset into memory."""
    path = Path(path)
    with path.open("rb") as source:
        header = source.read(DATASET_HEADER_SIZE)
        if len(header) != DATASET_HEADER_SIZE:
            raise ValueError("truncated dataset header")

        magic, version, layout_id, record_size, record_count = _HEADER.unpack(header)
        if magic != DATASET_MAGIC:
            raise ValueError("bad dataset magic")
        if version != DATASET_VERSION:
            raise ValueError("unsupported dataset version")
        if layout_id != DATASET_FEATURE_LAYOUT_ID:
            raise ValueError("unsupported dataset feature layout")
        if record_size != DATASET_RECORD_SIZE:
            raise ValueError("unsupported dataset record size")

        seen: set[int] = set()
        for _ in range(record_count):
            data = source.read(DATASET_RECORD_SIZE)
            if len(data) != DATASET_RECORD_SIZE:
                raise ValueError("truncated dataset record")
            record = _unpack_record(data)
            key = operator.index(record.zobrist)
            if key in seen:
                raise ValueError(f"duplicate zobrist key: {key}")
            seen.add(key)
            yield record

        if source.read(1):
            raise ValueError("trailing data after dataset records")


__all__ = [
    "DATASET_FEATURE_LAYOUT_ID",
    "DATASET_HEADER_SIZE",
    "DATASET_MAGIC",
    "DATASET_RECORD_SIZE",
    "DATASET_VERSION",
    "PositionRecord",
    "read_dataset",
    "write_dataset",
]
