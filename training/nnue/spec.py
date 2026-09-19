"""Constants and indexing rules for the reference HalfKP layout."""

BOARD_SQUARES = 64
RELATIVE_COLORS = 2
NON_KING_PIECE_TYPES = 5
FEATURES_PER_KING = RELATIVE_COLORS * NON_KING_PIECE_TYPES * BOARD_SQUARES
FEATURE_COUNT = BOARD_SQUARES * FEATURES_PER_KING

ACCUMULATOR_SIZE = 256
HIDDEN_SIZE = 32


def mirror_rank(square: int) -> int:
    """Mirror a square vertically while preserving its file."""
    if not 0 <= square < BOARD_SQUARES:
        raise ValueError(f"square must be in [0, 63], got {square}")
    return square ^ 56


def feature_index(
    king_square: int,
    relative_color: int,
    piece_type: int,
    piece_square: int,
) -> int:
    """Return a HalfKP index.

    ``piece_type`` is zero-based and excludes kings: pawn through queen are
    0 through 4. ``relative_color`` is 0 for a friendly piece and 1 for an
    enemy piece from the selected king's perspective.
    """
    if not 0 <= king_square < BOARD_SQUARES:
        raise ValueError(f"king square must be in [0, 63], got {king_square}")
    if relative_color not in (0, 1):
        raise ValueError(f"relative color must be 0 or 1, got {relative_color}")
    if not 0 <= piece_type < NON_KING_PIECE_TYPES:
        raise ValueError(f"piece type must be in [0, 4], got {piece_type}")
    if not 0 <= piece_square < BOARD_SQUARES:
        raise ValueError(f"piece square must be in [0, 63], got {piece_square}")

    piece_class = relative_color * NON_KING_PIECE_TYPES + piece_type
    return (
        king_square * FEATURES_PER_KING
        + piece_class * BOARD_SQUARES
        + piece_square
    )
