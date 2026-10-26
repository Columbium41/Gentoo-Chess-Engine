"""Constants and indexing rules for the reference HalfKP layout."""

BOARD_SQUARES = 64
RELATIVE_COLORS = 2
NON_KING_PIECE_TYPES = 5
FEATURES_PER_KING = RELATIVE_COLORS * NON_KING_PIECE_TYPES * BOARD_SQUARES
FEATURE_COUNT = BOARD_SQUARES * FEATURES_PER_KING

# Default (champion) widths.
ACCUMULATOR_SIZE = 256
HIDDEN_SIZE = 32
# Upper bounds of the v1 format and the C++ runtime (nnue::kMaxAccumulatorSize
# and nnue::kHiddenSize).
MAX_ACCUMULATOR_SIZE = 512
MAX_HIDDEN_SIZE = 32
# Accumulator/hidden pairs the trainers, exporter, and parity accept for
# production (non-fixture) networks.
SUPPORTED_ARCHITECTURES = frozenset({(64, 16), (256, 32), (512, 16), (512, 32)})

# Output buckets (layer stacks by material): the dense stack after the shared
# accumulator is replicated per bucket. One bucket is the v1 network; more
# buckets need the v2 weight format (nnue::kMaxOutputBuckets in C++).
MAX_OUTPUT_BUCKETS = 8
OUTPUT_BUCKET_FORMULA = "min(buckets - 1, (popcount(occupied) - 1) * buckets // 32)"


def output_bucket(non_king_pieces: int, buckets: int) -> int:
    """Bucket of a position with ``non_king_pieces`` non-king pieces.

    ``non_king_pieces`` is ``popcount(occupied) - 2``, the HalfKP feature
    count of either perspective. Matches C++ ``nnue::output_bucket``; with 8
    buckets this is ``(popcount(occupied) - 1) // 4``.
    """
    return min(buckets - 1, (non_king_pieces + 1) * buckets // 32)


def validate_output_buckets(buckets: int) -> int:
    if isinstance(buckets, bool) or not isinstance(buckets, int):
        raise ValueError("output_buckets must be an integer")
    if not 1 <= buckets <= MAX_OUTPUT_BUCKETS:
        raise ValueError(f"output_buckets must be in [1, {MAX_OUTPUT_BUCKETS}]")
    return buckets


def describe_architectures(architectures=SUPPORTED_ARCHITECTURES) -> str:
    """Human-readable list such as '64/16, 256/32, 512/16, and 512/32'."""
    names = [f"{accumulator}/{hidden}" for accumulator, hidden in sorted(architectures)]
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + ", and " + names[-1]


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
