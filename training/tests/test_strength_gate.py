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

    def _healthy_report(self, **summary_extra):
        return {
            "validation": {"count": 10},
            "positions": [],
            "matches": [{"stage": stage, "opponent": opponent,
                         "summary": {"raw_score": 0.75, "crashes": 0, "illegal_moves": 0,
                                     "time_forfeits": 0, "evaluator_fallbacks": 0,
                                     "evidence_valid": True, **summary_extra}}
                        for stage in ("short", "long")
                        for opponent in ("champion", "classical")],
        }

    def test_fallback_contaminated_match_is_never_passing_evidence(self):
        self.assertEqual(strength_gate.rejection_reasons(self._healthy_report()), [])
        report = self._healthy_report()
        report["matches"][1]["summary"].update(evaluator_fallbacks=2, evidence_valid=False)
        reasons = strength_gate.rejection_reasons(report)
        self.assertTrue(any("short match against classical" in r and "runtime fallback" in r
                            for r in reasons), reasons)

    def test_probe_fallback_is_structured_rejection(self):
        report = self._healthy_report()
        report["evaluator_fallback"] = {"stage": "probe", "error": "EvaluatorFallbackError: x"}
        self.assertTrue(any("runtime fallback during fixed-position probe" in r
                            for r in strength_gate.rejection_reasons(report)))

    def _fake_probe(self, status_lines, info_string=None, network=True):
        import chess.engine
        from unittest import mock
        position = {"id": "p", "fen": chess.STARTING_FEN, "best_move": "e2e4", "depth": 1}

        class Engine:
            protocol = object()
            def configure(self, options): pass
            def ping(self): pass
            def analyse(self, board, limit):
                info = {"pv": [chess.Move.from_uci("e2e4")], "score": chess.engine.PovScore(
                    chess.engine.Cp(10), chess.WHITE), "depth": 1, "nodes": 5}
                if info_string:
                    info["string"] = info_string
                return info
            def quit(self): pass

        with mock.patch.object(chess.engine.SimpleEngine, "popen_uci", return_value=Engine()), \
             mock.patch.object(strength_gate, "verify_engine_activation", return_value={"status": "confirmed"}), \
             mock.patch.object(strength_gate.match, "engine_identity", return_value={}), \
             mock.patch("training.uci_activation._isready_lines", return_value=status_lines):
            return strength_gate.probe(Path("engine"), Path("net.nnue") if network else None,
                                       [position], 1000)

    def test_probe_rejects_fallback_and_accepts_healthy_nnue(self):
        from training.uci_activation import EvaluatorFallbackError
        healthy = ["info string evaluator_status backend nnue fallback_evals 0", "readyok"]
        self.assertEqual(len(self._fake_probe(healthy)[2]), 1)
        failed = ["info string evaluator_status backend classical_fallback fallback_evals 3", "readyok"]
        with self.assertRaises(EvaluatorFallbackError):
            self._fake_probe(failed)
        with self.assertRaises(EvaluatorFallbackError):
            self._fake_probe(healthy, info_string="evaluator_status backend classical_fallback fallback_evals 1")
        # Classical reference engines are not subject to the NNUE check.
        self.assertEqual(len(self._fake_probe(failed, network=False)[2]), 1)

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

    def test_metrics_must_match_checkpoint_selection_identity(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "selected.pt"
            config = {"lr": 0.01}
            evaluation = {"metric_version": 2, "group_definitions": {}}
            from training.nnue.network_manifest import _sha256_json
            from training.nnue.train import _sha256
            identity = {"config_sha256": _sha256_json(config),
                        "validation_dataset_sha256": "a" * 64, "count": 3,
                        "metric_version": 2, "evaluation_config": evaluation,
                        "evaluation_config_sha256": _sha256_json(evaluation), "epoch": 2}
            validation = {"metric_version": 2, "count": 3, "mse": 0.1,
                          "sign_accuracy": 0.5, "calibration_error": 0.2}
            selection = {"epoch": 2, "criterion": "mse",
                         "history": [{"epoch": 2, "validation": validation}]}
            import torch
            torch.save({"epoch": 2, "config": config,
                        "dataset_manifest_sha256": "b" * 64,
                        "metadata": {"validation_identity": identity,
                                     "selection": selection}}, checkpoint)
            from training.nnue.train import _sha256 as file_sha256
            training = {"config": config, "config_sha256": identity["config_sha256"],
                        "dataset_manifest_sha256": "b" * 64,
                        "validation_identity": identity, "selection": selection}
            manifest = {"checkpoint": {"path": str(checkpoint), "sha256": file_sha256(checkpoint)},
                        "training": training}
            path = root / "selected.metrics.json"
            path.write_text(json.dumps({"checkpoint_sha256": "0" * 64,
                                        "config_sha256": identity["config_sha256"],
                                        "dataset_manifest_sha256": "b" * 64,
                                        "validation_dataset_sha256": "a" * 64,
                                        "count": 3, "metric_version": 2,
                                        "evaluation_config": evaluation,
                                        "evaluation_config_sha256": identity["evaluation_config_sha256"],
                                        "selection_metric": "mse", "epoch": 2,
                                        "metrics": validation}))
            with self.assertRaisesRegex(ValueError, "checkpoint"):
                strength_gate.load_validation(path, manifest)

            data = json.loads(path.read_text())
            data["checkpoint_sha256"] = file_sha256(checkpoint)
            for field, value in (("dataset_manifest_sha256", "c" * 64),
                                 ("epoch", 99), ("count", 4),
                                 ("config_sha256", "d" * 64),
                                 ("validation_dataset_sha256", "e" * 64)):
                changed = dict(data)
                changed[field] = value
                path.write_text(json.dumps(changed))
                with self.subTest(field=field), self.assertRaises(ValueError):
                    strength_gate.load_validation(path, manifest)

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

            path.write_text('8/8/8/8/8/8/8/4K3 w - - 0 1; id "invalid"; bm e1e2; depth 4;\n')
            with self.assertRaisesRegex(ValueError, "invalid board"):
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

    def _args(self, root, **overrides):
        engine = Path(__file__)
        values = dict(output=root / "gate.json", champion_record=root / "champion.json",
                      engine=engine, classical_engine=engine, champion_engine=engine,
                      candidate=root / "candidate.nnue", candidate_manifest=None,
                      champion=None, champion_manifest=None,
                      validation=root / "validation.json", parity=root / "parity.json",
                      integration_binary=engine, transition_binary=engine,
                      positions=root / "positions.epd", openings=root / "openings.epd")
        values.update(overrides)
        return SimpleNamespace(**values)

    def test_preflight_failure_publishes_bounded_blocked_record(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "candidate.nnue").write_bytes(b"network")
            (root / "gate.json").write_text('{"decision": "promote"}')
            args = self._args(root)
            report = strength_gate.run_gate(args, invocation=["--x"],
                                            invocation_source="captured")
            written = json.loads((root / "gate.json").read_text())
            self.assertEqual(written, report)
            self.assertEqual(written["decision"], "blocked")
            self.assertEqual(written["record_type"], "gate_preflight_failure")
            self.assertEqual(written["failed_prerequisite"], "candidate_manifest")
            self.assertEqual(written["invocation"]["argv"], ["--x"])
            self.assertIsNotNone(written["identities"]["candidate"]["sha256"])
            self.assertIsNotNone(written["replaced_prior_report_sha256"])
            self.assertFalse((root / "champion.json").exists())
            self.assertEqual(sorted(p.name for p in root.iterdir()),
                             ["candidate.nnue", "gate.json"])

    def test_preflight_failure_message_is_bounded(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            args = self._args(root, champion_record=None)
            error = ValueError("x" * 100000)
            record = strength_gate._publish_preflight_failure(
                args, None, "reconstructed", "parity", error, [], root / "m.json", [])
            self.assertLess(len((root / "gate.json").read_text()), 10000)
            self.assertEqual(record["failed_prerequisite"], "parity")

    def test_preflight_failure_preserves_immutable_prior_report(self):
        import os
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "candidate.nnue").write_bytes(b"network")
            (root / "gate.json").write_text('{"decision": "promote"}')
            os.chmod(root / "gate.json", 0o444)
            try:
                if os.access(root / "gate.json", os.W_OK):
                    self.skipTest("cannot make file read-only")
                with self.assertRaises(OSError):
                    strength_gate.run_gate(self._args(root))
                self.assertEqual((root / "gate.json").read_text(),
                                 '{"decision": "promote"}')
            finally:
                os.chmod(root / "gate.json", 0o644)

    def test_preflight_failure_never_overwrites_manifest_referenced_input(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "candidate.nnue").write_bytes(b"network")
            checkpoint = root / "gate.json"
            checkpoint.write_text("checkpoint")
            (root / "candidate.manifest.json").write_text(
                json.dumps({"checkpoint": {"path": str(checkpoint)}}))
            with self.assertRaises((OSError, ValueError)):
                strength_gate.run_gate(self._args(root))
            self.assertEqual(checkpoint.read_text(), "checkpoint")

    def test_main_returns_two_for_blocked_preflight(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "candidate.nnue").write_bytes(b"network")
            argv = ["--engine", __file__, "--candidate", str(root / "candidate.nnue"),
                    "--validation", str(root / "v.json"), "--parity", str(root / "p.json"),
                    "--integration-binary", __file__, "--transition-binary", __file__,
                    "--output", str(root / "gate.json")]
            self.assertEqual(strength_gate.main(argv), 2)
            self.assertEqual(json.loads((root / "gate.json").read_text())["decision"],
                             "blocked")


if __name__ == "__main__":
    unittest.main()
