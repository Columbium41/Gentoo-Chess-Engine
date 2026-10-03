"""Streaming binary dataset format for Phase 6 NNUE positions."""

from __future__ import annotations

import math
import operator
import struct
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

from .format import FEATURE_LAYOUT_ID
from .sample_positions import zobrist_key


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


def _validate_record(record: PositionRecord):
    """Validate ``record`` and return the reconstructed python-chess board."""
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
    board = _board_from_record(record)
    if not board.is_valid():
        raise ValueError("board/state is not a valid chess position")
    if zobrist_key(board) != record.zobrist:
        raise ValueError("zobrist key does not match board/state")
    return board


def _board_from_record(record: PositionRecord):
    try:
        import chess
    except ModuleNotFoundError as error:
        raise ValueError("python-chess is required to validate dataset boards") from error
    # Codes 1-6 are white pawn..king and 7-12 black. Filling python-chess's
    # documented piece bitboards directly yields the same board as calling
    # set_piece_at for each square, without its per-square bookkeeping.
    masks = [0] * 13
    for square, code in enumerate(record.board):
        if code > 12:
            raise ValueError(f"unsupported piece code: {code}")
        if code:
            masks[code] |= chess.BB_SQUARES[square]
    board = chess.Board(None)
    board.pawns = masks[1] | masks[7]
    board.knights = masks[2] | masks[8]
    board.bishops = masks[3] | masks[9]
    board.rooks = masks[4] | masks[10]
    board.queens = masks[5] | masks[11]
    board.kings = masks[6] | masks[12]
    white = masks[1] | masks[2] | masks[3] | masks[4] | masks[5] | masks[6]
    black = masks[7] | masks[8] | masks[9] | masks[10] | masks[11] | masks[12]
    board.occupied_co[chess.WHITE] = white
    board.occupied_co[chess.BLACK] = black
    board.occupied = white | black
    board.turn = bool(record.side_to_move)
    rights = 0
    for enabled, square in zip(
        (1, 2, 4, 8), (chess.H1, chess.A1, chess.H8, chess.A8)
    ):
        if record.castling_rights & enabled:
            rights |= chess.BB_SQUARES[square]
    board.castling_rights = rights
    board.ep_square = None if record.en_passant_square == -1 else record.en_passant_square
    board.halfmove_clock = 0
    board.fullmove_number = max(1, record.ply // 2 + 1)
    return board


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
    return _unpack_validated(data)[0]


def _unpack_validated(data: bytes):
    if len(data) != DATASET_RECORD_SIZE:
        raise ValueError("truncated dataset record")
    record = PositionRecord(*_RECORD.unpack(data))
    return record, _validate_record(record)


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
    for record, _ in read_validated_boards(path):
        yield record


def read_validated_boards(path: Path):
    """Yield ``(record, board)`` pairs, reusing the board built for validation.

    Each board is a fresh python-chess object owned by the caller; nothing is
    cached across records. Validation and errors match ``read_dataset``.
    """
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
            record, board = _unpack_validated(data)
            key = operator.index(record.zobrist)
            if key in seen:
                raise ValueError(f"duplicate zobrist key: {key}")
            seen.add(key)
            yield record, board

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
    "read_validated_boards",
    "write_dataset",
]
