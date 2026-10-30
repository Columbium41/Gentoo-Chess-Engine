"""HalfKAv2_hm features (NNUE weight format v3, feature layout id 2).

See ``docs/nnue-v3-format.md`` section 2. For perspective ``c``, squares are
oriented (``sq ^ 56`` for black), then mirrored horizontally (``^ 7``) when
the oriented own king is on files e-h. The king bucket is the mirrored king
square's rank * 4 + file (0..31), and every piece, both kings included, is an
active feature ``bucket * 704 + plane * 64 + square``. Own P..Q are planes
0..4, the other side's P..Q 5..9, and either king plane 10.

``halfka_feature_indices`` is the per-position reference written directly
from the spec; ``halfka_bags`` is the vectorized NumPy version the trainer
uses on packed ``board`` columns (codes 1-6 white P..K, 7-12 black P..K).
"""

from __future__ import annotations

import numpy as np

from .features import board_pieces

HALFKA_FEATURE_LAYOUT_ID = 2
HALFKA_KING_BUCKETS = 32
HALFKA_PLANES = 11
HALFKA_FEATURES_PER_BUCKET = HALFKA_PLANES * 64
HALFKA_FEATURE_COUNT = HALFKA_KING_BUCKETS * HALFKA_FEATURES_PER_BUCKET
KING_PLANE = 10
MAX_ACTIVE_FEATURES = 32


def _perspective_indices(position, perspective: bool, pieces) -> list[int]:
    king = position.king(perspective)
    if king is None:
        raise ValueError(f"position has no {'white' if perspective else 'black'} king")
    orient = 0 if perspective else 56
    k = king ^ orient
    flip = 7 if (k & 7) >= 4 else 0
    mirrored = k ^ flip
    bucket = (mirrored >> 3) * 4 + (mirrored & 7)
    indices = []
    for square, piece_type, color in pieces:
        if not 1 <= piece_type <= 6:
            raise ValueError(f"unsupported piece type {piece_type}")
        if piece_type == 6:
            plane = KING_PLANE
        else:
            plane = piece_type - 1 + (0 if bool(color) == perspective else 5)
        indices.append(bucket * HALFKA_FEATURES_PER_BUCKET + plane * 64
                       + (square ^ orient ^ flip))
    indices.sort()
    return indices


def halfka_feature_indices(position, pieces=None) -> tuple[list[int], list[int]]:
    """Sorted ``(white_perspective, black_perspective)`` HalfKAv2_hm indices."""
    if pieces is None:
        pieces = board_pieces(position)
    return (_perspective_indices(position, True, pieces),
            _perspective_indices(position, False, pieces))


def _index_table(perspective_white: bool) -> np.ndarray:
    """``table[king_square, code, square]`` feature index for one perspective."""
    king = np.arange(64).reshape(64, 1, 1)
    code = np.arange(13).reshape(1, 13, 1)
    square = np.arange(64).reshape(1, 1, 64)
    orient = 0 if perspective_white else 56
    k = king ^ orient
    flip = np.where((k & 7) >= 4, 7, 0)
    mirrored = k ^ flip
    bucket = (mirrored >> 3) * 4 + (mirrored & 7)
    piece_type = (code - 1) % 6
    white_piece = code <= 6
    own = white_piece if perspective_white else ~white_piece
    plane = np.where(piece_type == 5, KING_PLANE, piece_type + np.where(own, 0, 5))
    table = bucket * HALFKA_FEATURES_PER_BUCKET + plane * 64 + (square ^ orient ^ flip)
    # Code 0 (empty) never reaches a lookup; mark it invalid all the same.
    table = np.where(code == 0, -1, table)
    return np.ascontiguousarray(table.reshape(-1), dtype=np.int64)


_WHITE_TABLE = _index_table(True)
_BLACK_TABLE = _index_table(False)


def halfka_bags(boards):
    """Return ``(white_indices, black_indices, offsets)`` HalfKAv2_hm bags.

    One bag per row holds every occupied square (kings included), so both
    perspectives share ``offsets``. Matches ``halfka_feature_indices`` per row
    as multisets. Each index is one table lookup on
    ``(king_square, code, square)``.
    """
    boards = np.asarray(boards, dtype=np.uint8)
    if boards.ndim != 2 or boards.shape[1] != 64:
        raise ValueError("boards must have shape (rows, 64)")
    white_king = boards == 6
    black_king = boards == 12
    if not (white_king.sum(axis=1) == 1).all() or not (black_king.sum(axis=1) == 1).all():
        raise ValueError("every board needs exactly one king of each color")
    if (boards > 12).any():
        raise ValueError("board codes must be in [0, 12]")
    occupied = boards != 0
    counts = occupied.sum(axis=1)
    if (counts > MAX_ACTIVE_FEATURES).any():
        raise ValueError(f"a board has more than {MAX_ACTIVE_FEATURES} pieces")
    rows, squares = np.nonzero(occupied)
    piece_square = boards[rows, squares].astype(np.int64) * 64 + squares
    white = _WHITE_TABLE[np.argmax(white_king, axis=1)[rows] * (13 * 64) + piece_square]
    black = _BLACK_TABLE[np.argmax(black_king, axis=1)[rows] * (13 * 64) + piece_square]
    offsets = np.zeros(len(boards), dtype=np.int64)
    np.cumsum(counts[:-1], out=offsets[1:])
    return white, black, offsets


__all__ = ["HALFKA_FEATURE_COUNT", "HALFKA_FEATURE_LAYOUT_ID", "HALFKA_FEATURES_PER_BUCKET",
           "KING_PLANE", "MAX_ACTIVE_FEATURES", "halfka_bags", "halfka_feature_indices"]
