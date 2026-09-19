"""Deterministic HalfKP feature extraction for python-chess-compatible boards."""

from typing import Mapping, Protocol, Tuple

from .spec import feature_index, mirror_rank


class Piece(Protocol):
    color: bool
    piece_type: int


class Board(Protocol):
    def king(self, color: bool):
        ...

    def piece_map(self) -> Mapping[int, Piece]:
        ...


def _perspective_features(position: Board, perspective_color: bool) -> list[int]:
    king_square = position.king(perspective_color)
    if king_square is None:
        side = "white" if perspective_color else "black"
        raise ValueError(f"position has no {side} king")
    if not 0 <= king_square < 64:
        raise ValueError(f"king square must be in [0, 63], got {king_square}")

    oriented_king = (
        king_square if perspective_color else mirror_rank(king_square)
    )
    indices = []
    for square, piece in position.piece_map().items():
        piece_type = piece.piece_type
        if piece_type == 6:
            continue
        if not 1 <= piece_type <= 5:
            raise ValueError(f"unsupported piece type {piece_type}")
        if not 0 <= square < 64:
            raise ValueError(f"piece square must be in [0, 63], got {square}")

        relative_color = 0 if bool(piece.color) == perspective_color else 1
        oriented_square = square if perspective_color else mirror_rank(square)
        indices.append(
            feature_index(
                oriented_king,
                relative_color,
                piece_type - 1,
                oriented_square,
            )
        )
    indices.sort()
    return indices


def feature_indices(position: Board) -> Tuple[list[int], list[int]]:
    """Return sorted ``(white_perspective, black_perspective)`` indices.

    The black perspective mirrors ranks and defines relative piece color from
    the black king's point of view. The tuple order is fixed; callers that
    need a side-to-move input order should swap it for a black-to-move board.
    """
    return (
        _perspective_features(position, True),
        _perspective_features(position, False),
    )
