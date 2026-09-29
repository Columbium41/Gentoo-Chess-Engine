import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import chess

from training import strength_gate


class StrengthGateTest(unittest.TestCase):
    def test_default_tactical_moves_are_immediate_decisive_tactics(self):
        positions = strength_gate.load_positions(
            strength_gate.ROOT / "tools/match_positions.epd"
        )
        self.assertGreaterEqual(len(positions), 4)
        for position in positions:
            board = chess.Board(position["fen"])
            move = chess.Move.from_uci(position["best_move"])
            captured = board.piece_at(move.to_square)
            board.push(move)
            self.assertTrue(
                board.is_checkmate() or
                (captured is not None and captured.piece_type >= chess.ROOK),
                position["id"],
            )

    def test_tactical_regression_blocks_promotion_even_after_winning_matches(self):
        report = {
            "validation": {"count": 10, "mse": 0.2, "sign_accuracy": 0.6,
                           "calibration_error": 0.1},
            "positions": [{"id": "fork", "best_move": "e2e4",
                           "candidate": {"move": "d2d4"},
                           "champion": {"move": "e2e4"},
                           "classical": {"move": "e2e4"}}],
            "matches": [{"stage": stage, "opponent": opponent,
                         "summary": {"raw_score": 0.75, "crashes": 0,
                                     "illegal_moves": 0, "time_forfeits": 0}}
                        for stage in ("short", "long")
                        for opponent in ("champion", "classical")],
        }
        reasons = strength_gate.rejection_reasons(report)
        self.assertIn("tactical regression: fork against champion", reasons)

    def test_match_failure_or_losing_long_match_blocks_promotion(self):
        report = {
            "validation": {"count": 10, "mse": 0.2, "sign_accuracy": 0.6,
                           "calibration_error": 0.1},
            "positions": [],
            "matches": [{"stage": "long", "opponent": "champion",
                         "summary": {"raw_score": 0.4, "crashes": 0,
                                     "illegal_moves": 1, "time_forfeits": 0}}],
        }
        reasons = strength_gate.rejection_reasons(report)
        self.assertIn("long match against champion scored below 0.5", reasons)
        self.assertIn("long match against champion had illegal moves", reasons)

    def test_validation_metrics_must_be_complete_and_match_network_dataset(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "metrics.json"
            path.write_text(json.dumps({"dataset_manifest_sha256": "a" * 64,
                                        "validation": {"count": 3, "mse": 0.1}}))
            with self.assertRaisesRegex(ValueError, "validation metrics"):
                strength_gate.load_validation(path, "a" * 64)
            path.write_text(json.dumps({"dataset_manifest_sha256": "b" * 64,
                                        "validation": {"count": 3, "mse": 0.1,
                                                       "sign_accuracy": 0.5,
                                                       "calibration_error": 0.2}}))
            with self.assertRaisesRegex(ValueError, "dataset"):
                strength_gate.load_validation(path, "a" * 64)

    def test_fixed_suite_requires_legal_best_move_and_positive_depth(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "positions.epd"
            path.write_text('3q3k/8/8/8/8/8/8/3RK3 w - - 0 1; id "queen"; bm d1d8; depth 4;\n')
            positions = strength_gate.load_positions(path)
            self.assertEqual((positions[0]["id"], positions[0]["best_move"],
                              positions[0]["depth"]), ("queen", "d1d8", 4))
            path.write_text('3q3k/8/8/8/8/8/8/3RK3 w - - 0 1; id "queen"; bm a1a8; depth 4;\n')
            with self.assertRaisesRegex(ValueError, "illegal best move"):
                strength_gate.load_positions(path)

    def test_promotion_record_cannot_replace_gate_report(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "gate.json"
            engine = Path(__file__)
            args = SimpleNamespace(output=output, champion_record=output,
                                   engine=engine, classical_engine=engine,
                                   champion_engine=engine, candidate=Path(directory) / "candidate.nnue",
                                   candidate_manifest=None)
            with self.assertRaisesRegex(ValueError, "promotion record"):
                strength_gate.run_gate(args)

    def test_promotion_record_cannot_replace_network(self):
        with tempfile.TemporaryDirectory() as directory:
            network = Path(directory) / "candidate.nnue"
            network.write_bytes(b"network")
            engine = Path(__file__)
            args = SimpleNamespace(output=Path(directory) / "gate.json",
                                   champion_record=network, engine=engine,
                                   classical_engine=engine, champion_engine=engine,
                                   candidate=network, candidate_manifest=None)
            with self.assertRaisesRegex(ValueError, "promotion record"):
                strength_gate.run_gate(args)

    def test_gate_report_cannot_replace_network(self):
        with tempfile.TemporaryDirectory() as directory:
            network = Path(directory) / "candidate.nnue"
            network.write_bytes(b"network")
            engine = Path(__file__)
            args = SimpleNamespace(output=network, champion_record=None,
                                   engine=engine, classical_engine=engine,
                                   champion_engine=engine, candidate=network,
                                   candidate_manifest=None)
            with self.assertRaisesRegex(ValueError, "gate report"):
                strength_gate.run_gate(args)


if __name__ == "__main__":
    unittest.main()
