import unittest
from dataclasses import dataclass

from training.nnue.features import feature_indices
from training.nnue.spec import feature_index


@dataclass(frozen=True)
class FakePiece:
    color: bool
    piece_type: int


class FakeBoard:
    def __init__(self, pieces):
        self._pieces = dict(pieces)

    def king(self, color):
        for square, piece in self._pieces.items():
            if piece.color == color and piece.piece_type == 6:
                return square
        return None

    def piece_map(self):
        return dict(self._pieces)


def piece(square, color, piece_type):
    return square, FakePiece(color, piece_type)


class FeatureIndexTest(unittest.TestCase):
    def test_feature_index_uses_halfkp_dimensions(self):
        self.assertEqual(feature_index(4, 0, 0, 0), 4 * 640)
        self.assertEqual(feature_index(60, 1, 4, 63), 60 * 640 + 9 * 64 + 63)

    def test_starting_position_has_exact_white_and_black_lists(self):
        board = FakeBoard([
            piece(0, True, 4), piece(1, True, 2), piece(2, True, 3),
            piece(3, True, 5), piece(4, True, 6), piece(5, True, 3),
            piece(6, True, 2), piece(7, True, 4),
            *[piece(square, True, 1) for square in range(8, 16)],
            *[piece(square, False, 1) for square in range(48, 56)],
            piece(56, False, 4), piece(57, False, 2),
            piece(58, False, 3), piece(59, False, 5),
            piece(60, False, 6), piece(61, False, 3),
            piece(62, False, 2), piece(63, False, 4),
        ])

        expected = [
            *range(2568, 2576), 2625, 2630, 2690, 2693, 2752, 2759,
            2819, *range(2928, 2936), 3001, 3006, 3066, 3069, 3128,
            3135, 3195,
        ]
        white, black = feature_indices(board)
        self.assertEqual(white, expected)
        self.assertEqual(black, expected)

    def test_capture_fixture_removes_captured_piece_and_moves_capturer(self):
        before = FakeBoard([
            piece(4, True, 6), piece(60, False, 6),
            piece(28, True, 1), piece(35, False, 2),
        ])
        after = FakeBoard([
            piece(4, True, 6), piece(60, False, 6),
            piece(35, True, 1),
        ])

        self.assertEqual(
            feature_indices(before),
            ([2588, 2979], [2651, 2916]),
        )
        self.assertEqual(
            feature_indices(after),
            ([2595], [2907]),
        )

    def test_promotion_fixture_replaces_pawn_with_queen(self):
        before = FakeBoard([
            piece(4, True, 6), piece(60, False, 6), piece(48, True, 1),
        ])
        after = FakeBoard([
            piece(4, True, 6), piece(60, False, 6), piece(56, True, 5),
        ])

        self.assertEqual(feature_indices(before), ([2608], [2888]))
        self.assertEqual(feature_indices(after), ([2872], [3136]))

    def test_king_move_mirrors_only_the_moved_perspective_king_square(self):
        before = FakeBoard([
            piece(4, True, 6), piece(60, False, 6), piece(12, True, 1),
        ])
        after = FakeBoard([
            piece(13, True, 6), piece(60, False, 6), piece(12, True, 1),
        ])

        self.assertEqual(feature_indices(before), ([2572], [2932]))
        self.assertEqual(feature_indices(after), ([8332], [2932]))


if __name__ == "__main__":
    unittest.main()
