"""Deterministic HalfKP feature extraction for python-chess-compatible boards."""

from typing import Mapping, Protocol, Tuple

try:
    import chess as _chess
except ModuleNotFoundError:  # feature extraction also accepts protocol boards
    _chess = None

from .spec import BOARD_SQUARES, FEATURES_PER_KING, NON_KING_PIECE_TYPES


class Piece(Protocol):
    color: bool
    piece_type: int


class Board(Protocol):
    def king(self, color: bool):
        ...

    def piece_map(self) -> Mapping[int, Piece]:
        ...


def board_pieces(position: Board) -> list[tuple[int, int, bool]]:
    """Return ``(square, piece_type, color)`` for every piece on ``position``.

    python-chess boards are read directly from their piece bitboards, which is
    the same data ``piece_map`` decodes; other boards use ``piece_map``.
    """
    if _chess is not None and isinstance(position, _chess.Board):
        pieces = []
        for color in (True, False):
            for piece_type in range(1, 7):
                mask = position.pieces_mask(piece_type, color)
                pieces.extend((square, piece_type, color)
                              for square in _chess.scan_forward(mask))
        return pieces
    return [(square, piece.piece_type, piece.color)
            for square, piece in position.piece_map().items()]


def _perspective_features(position: Board, perspective_color: bool,
                          pieces: list[tuple[int, int, bool]]) -> list[int]:
    king_square = position.king(perspective_color)
    if king_square is None:
        side = "white" if perspective_color else "black"
        raise ValueError(f"position has no {side} king")
    if not 0 <= king_square < 64:
        raise ValueError(f"king square must be in [0, 63], got {king_square}")

    # Equivalent to spec.feature_index(oriented_king, relative_color,
    # piece_type - 1, oriented_square) with mirror_rank(square) == square ^ 56;
    # every range check that function performs is made explicitly here.
    oriented_king = king_square if perspective_color else king_square ^ 56
    king_base = oriented_king * FEATURES_PER_KING
    mirror = 0 if perspective_color else 56
    indices = []
    for square, piece_type, color in pieces:
        if piece_type == 6:
            continue
        if not 1 <= piece_type <= 5:
            raise ValueError(f"unsupported piece type {piece_type}")
        if not 0 <= square < 64:
            raise ValueError(f"piece square must be in [0, 63], got {square}")

        relative_color = 0 if bool(color) == perspective_color else 1
        indices.append(
            king_base
            + (relative_color * NON_KING_PIECE_TYPES + piece_type - 1) * BOARD_SQUARES
            + (square ^ mirror)
        )
    indices.sort()
    return indices


def feature_indices(position: Board, pieces=None) -> Tuple[list[int], list[int]]:
    """Return sorted ``(white_perspective, black_perspective)`` indices.

    The black perspective mirrors ranks and defines relative piece color from
    the black king's point of view. The tuple order is fixed; callers that
    need a side-to-move input order should swap it for a black-to-move board.
    ``pieces`` may pass a ``board_pieces(position)`` result already computed
    for the same unchanged board.
    """
    if pieces is None:
        pieces = board_pieces(position)
    return (
        _perspective_features(position, True, pieces),
        _perspective_features(position, False, pieces),
    )
