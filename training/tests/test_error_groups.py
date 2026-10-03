import json
import tempfile
import unittest
from pathlib import Path

import chess

try:
    import torch
except ModuleNotFoundError:
    torch = None

from training.nnue.dataset import PositionRecord, write_dataset
from training.nnue.sample_positions import zobrist_key

if torch is not None:
    from training.nnue import error_groups as eg
    from training.nnue.model import NnueModel


def _record(board, target, source=1):
    codes = bytes((piece.piece_type + (0 if piece.color else 6)) if (piece := board.piece_at(sq)) else 0
                  for sq in range(64))
    rights = sum(bit for bit, square in ((1, chess.H1), (2, chess.A1), (4, chess.H8), (8, chess.A8))
                 if board.castling_rights & chess.BB_SQUARES[square])
    return PositionRecord(zobrist_key(board), codes, int(board.turn), rights, -1,
                          2 * (board.fullmove_number - 1) + (0 if board.turn else 1), target, source)


def _board(*pieces, turn=True):
    board = chess.Board(None)
    board.set_piece_at(chess.E1, chess.Piece(chess.KING, chess.WHITE))
    board.set_piece_at(chess.E8, chess.Piece(chess.KING, chess.BLACK))
    for square, piece_type, color in pieces:
        board.set_piece_at(square, chess.Piece(piece_type, color))
    board.turn = turn
    return board


@unittest.skipUnless(torch is not None, "PyTorch is not installed")
class ErrorGroupTest(unittest.TestCase):
    def test_training_coverage_counts_rows_per_perspective_feature(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train.nnd"
            boards = [_board((chess.A2, chess.PAWN, True)),
                      _board((chess.A2, chess.PAWN, True), (chess.B7, chess.PAWN, False)),
                      _board((chess.D4, chess.KNIGHT, False))]
            write_dataset(path, [_record(b, 0.1) for b in boards])
            coverage = eg.training_coverage(path)
            self.assertEqual(coverage["rows"], 3)
            self.assertEqual(int(coverage["features"][0].sum()), 4)
            self.assertEqual(int(coverage["features"][0].max()), 2)
            self.assertEqual(int(coverage["kings"][0, chess.E1]), 3)
            self.assertEqual(int(coverage["kings"][1, chess.E8 ^ 56]), 3)

            seen = eg.describe_position(_board((chess.A2, chess.PAWN, True)), coverage)
            self.assertEqual((seen["unseen_features"], seen["rare_features"], seen["min_feature_frequency"]),
                             (0, 2, 2))
            unseen = eg.describe_position(_board((chess.H7, chess.QUEEN, False)), coverage)
            self.assertEqual(unseen["unseen_features"], 2)
            self.assertEqual(unseen["material_balance_stm"], -9)
            self.assertEqual(unseen["total_material"], 9)

    def test_stratified_excess_removes_confounded_raw_difference(self):
        # Exposure is concentrated in the high-error stratum but has no effect within strata.
        rows = []
        for stratum_name, value, exposed_count, other_count in (("a", 0.0, 2, 8), ("b", 1.0, 8, 2)):
            for index in range(exposed_count + other_count):
                rows.append({"s": stratum_name, "exposed": index < exposed_count,
                             "squared_error": value + (0.01 if index % 2 else 0.0)})
        result = eg.stratified_excess(rows, lambda r: r["exposed"], stratum_of=lambda r: r["s"])
        self.assertGreater(result["raw_difference"], 0.5)
        self.assertAlmostEqual(result["stratified_difference"], 0.0, places=2)
        self.assertEqual(result["exposed_rows_covered"], 10)

    def test_stratified_excess_reports_uncovered_strata(self):
        rows = [{"s": "only", "exposed": True, "squared_error": 1.0}] * 3
        result = eg.stratified_excess(rows, lambda r: r["exposed"], stratum_of=lambda r: r["s"])
        self.assertIsNone(result["stratified_difference"])
        self.assertEqual(result["exposed_rows_uncovered"], 3)

    def test_wilson_interval_bounds(self):
        low, high = eg.wilson(0, 10)
        self.assertEqual(low, 0.0)
        self.assertLess(high, 0.35)
        self.assertEqual(eg.wilson(0, 0), [None, None])

    def test_explains_failure_requires_model_specific_gain_loss(self):
        # Exposed rows have larger targets and the same zero prediction: the excess
        # squared error is target energy, not a coverage-specific model error.
        rows = []
        for index in range(40):
            exposed = index % 2 == 0
            target = (0.8 if exposed else 0.2) + 0.001 * index
            rows.append({"phase": "middlegame", "material_balance_stm": 0, "total_material": 60,
                         "target": target, "prediction": 0.0, "squared_error": target ** 2,
                         "target_energy": target ** 2, "model_gain": 0.0, "sign_error": 1,
                         "unseen_features": int(exposed), "rare_features": 0,
                         "king_square_train_rows_min": 5000})
        tests = eg.coverage_tests(rows, eg.stratum_without_target)["any_unseen_feature"]
        self.assertGreater(tests["squared_error"]["stratified_ci95"][0], 0)
        self.assertGreater(tests["attributable_fraction_of_total_squared_error"], 0.1)
        self.assertFalse(tests["explains_failure"])
        for index, row in enumerate(rows):  # now the model helps unexposed rows only
            if not row["unseen_features"]:
                row["model_gain"] = 0.03 + 0.001 * index
        tests = eg.coverage_tests(rows, eg.stratum_without_target)["any_unseen_feature"]
        self.assertTrue(tests["explains_failure"])

    def test_analyze_and_sibling_ranking_end_to_end(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train, holdout = root / "train.nnd", root / "holdout.nnd"
            write_dataset(train, [_record(_board((chess.A2, chess.PAWN, True)), 0.2),
                                  _record(_board((chess.B2, chess.PAWN, True)), 0.3)])
            write_dataset(holdout, [_record(_board((chess.A2, chess.PAWN, True)), 0.2),
                                    _record(_board((chess.H7, chess.QUEEN, False), turn=False), 0.9),
                                    _record(_board((chess.C3, chess.KNIGHT, True)), -0.4)])
            parent = chess.Board("4k3/8/8/8/8/2n5/3P4/4K3 w - - 0 1")
            lines = []
            for move, target in (("d2c3", 0.5), ("d2d3", -0.3), ("e1f2", -0.1)):
                child = parent.copy()
                child.push(chess.Move.from_uci(move))
                lines.append({"fen": child.fen(), "parent_fen": parent.fen(), "moves": [move],
                              "parent_zobrist": zobrist_key(parent), "target": target, "ply": 1})
            source = root / "pairs.jsonl"
            source.write_text("".join(json.dumps(line) + "\n" for line in lines))
            checkpoint = root / "model.pt"
            model = NnueModel(accumulator_size=4, hidden_size=4)
            config = {"feature_count": 40960, "accumulator_size": 4, "hidden_size": 4}
            torch.save({"config": config, "model_state_dict": model.state_dict()}, checkpoint)

            output = root / "report.json"
            self.assertEqual(eg.main([str(checkpoint), str(train), "--holdout", f"h={holdout}",
                                      "--ranking-source", f"p={source}", "--output", str(output)]), 0)
            report = json.loads(output.read_text())
            holdout_report = report["holdouts"]["h"]
            self.assertEqual(holdout_report["overall"]["count"], 3)
            self.assertEqual(sum(g["count"] for g in holdout_report["groups"]["unseen_features"].values()), 3)
            self.assertEqual(holdout_report["groups"]["unseen_features"]["0"]["count"], 1)
            self.assertIn("any_unseen_feature", holdout_report["coverage_tests"])
            self.assertIn("any_unseen_feature", holdout_report["coverage_tests_label_free_strata"])
            self.assertEqual(report["ranking"]["p"]["pairs"], 3)
            self.assertEqual(report["training_coverage"]["rows"], 2)
            # Existing reports are never overwritten.
            self.assertEqual(eg.main([str(checkpoint), str(train), "--holdout", f"h={holdout}",
                                      "--output", str(output)]), 1)


if __name__ == "__main__":
    unittest.main()
