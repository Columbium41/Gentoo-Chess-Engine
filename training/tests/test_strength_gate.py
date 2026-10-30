import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import chess

from training import strength_gate


V3_HEADER = b"CHNNUE01" + (3).to_bytes(2, "little") + bytes(54)
V3_PARITY = {
    "kind": "nnue-v3-candidate-parity", "report_sha256": "d" * 64, "status": "passed",
    "required_coverage_satisfied": True,
    "parity": {"positions": 3000, "coverage": {"white_king_moves": 30}},
    "float_vs_integer": {"forward": "quantized", "max_abs_difference": 1e-6},
    "tolerances": {"qat_max_abs_runtime_units": 1e-3},
    "helper": {"path": "/h", "sha256": "h" * 64,
               "build": {"build_type": "Release", "build_identity": "b" * 64}},
    "engine": {"path": "/e", "sha256": "e" * 64,
               "activation": {"status": "confirmed", "build_identity": "b" * 64}},
}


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

    # --- champion SPRT stage ---
    def _sprt_item(self, outcome="H1", **summary_extra):
        summary = {"raw_score": 0.56, "crashes": 0, "illegal_moves": 0, "time_forfeits": 0,
                   "evaluator_fallbacks": 0, "evidence_valid": True,
                   "sprt": {"outcome": outcome, "llr": 3.0 if outcome == "H1" else -3.0,
                            "lower_bound": -2.944, "upper_bound": 2.944, "games_used": 400},
                   **summary_extra}
        return {"stage": "sprt", "opponent": "champion", "summary": summary}

    def _sprt_report(self, outcome="H1", long_champion_score=0.15, **summary_extra):
        report = self._healthy_report()
        for item in report["matches"]:
            if (item["stage"], item["opponent"]) == ("long", "champion"):
                item["summary"]["raw_score"] = long_champion_score
        report["champion_sprt"] = {"elo0": 0.0, "elo1": 10.0}
        report["sprt_champion"] = self._sprt_item(outcome, **summary_extra)
        return report

    def test_sprt_h1_promotes_despite_low_long_champion_score(self):
        self.assertEqual(strength_gate.rejection_reasons(self._sprt_report("H1")), [])

    def test_sprt_h0_and_inconclusive_reject(self):
        h0 = strength_gate.rejection_reasons(self._sprt_report("H0"))
        self.assertEqual(len(h0), 1)
        self.assertIn("accepted H0", h0[0])
        inconclusive = strength_gate.rejection_reasons(self._sprt_report("inconclusive"))
        self.assertEqual(len(inconclusive), 1)
        self.assertIn("inconclusive at the game cap", inconclusive[0])

    def test_sprt_stage_errors_reject_even_with_h1(self):
        for key, text in (("crashes", "crashes"), ("illegal_moves", "illegal moves"),
                          ("time_forfeits", "time forfeits")):
            reasons = strength_gate.rejection_reasons(self._sprt_report("H1", **{key: 1}))
            self.assertIn(f"SPRT match against champion had {text}", reasons)
        reasons = strength_gate.rejection_reasons(
            self._sprt_report("H1", evaluator_fallbacks=1, evidence_valid=False))
        self.assertTrue(any("SPRT match against champion" in r and "fallback" in r
                            for r in reasons), reasons)

    def test_missing_sprt_stage_rejects_when_requested(self):
        report = self._sprt_report()
        del report["sprt_champion"]
        self.assertIn("SPRT match against champion did not run",
                      strength_gate.rejection_reasons(report))

    def test_without_sprt_flag_old_long_champion_rule_applies(self):
        report = self._healthy_report()
        for item in report["matches"]:
            if (item["stage"], item["opponent"]) == ("long", "champion"):
                item["summary"]["raw_score"] = 0.15
        self.assertEqual(strength_gate.rejection_reasons(report),
                         ["long match against champion scored below 0.5"])

    def test_sprt_does_not_relax_classical_long_threshold(self):
        report = self._sprt_report("H1")
        for item in report["matches"]:
            if (item["stage"], item["opponent"]) == ("long", "classical"):
                item["summary"]["raw_score"] = 0.3
        self.assertEqual(strength_gate.rejection_reasons(report),
                         ["long match against classical scored below 0.5"])

    def _run_gate_with_stubs(self, root, outcome, candidate_bytes=b"c", mocks=None,
                             **extra_args):
        from unittest import mock
        (root / "candidate.nnue").write_bytes(candidate_bytes)
        (root / "champion.nnue").write_bytes(b"h")
        for name in ("validation.json", "parity.json", "positions.epd", "openings.epd",
                     "sprt_openings.epd"):
            (root / name).write_text("x")
        commands = []

        def fake_run_match(parsed, invocation, invocation_source):
            commands.append(invocation)
            output = Path(parsed.output)
            output.write_text("{}")
            output.with_suffix(".pgn").write_text("pgn")
            is_sprt = parsed.sprt is not None
            long_champion = "--move-time-ms" in invocation and "--engine-b-nnue-file" in invocation
            summary = {"engine_a_wins": 6, "engine_b_wins": 4, "draws": 10,
                       "raw_score": 0.3 if long_champion else 0.56, "crashes": 0,
                       "illegal_moves": 0, "time_forfeits": 0, "evaluator_fallbacks": 0,
                       "evidence_valid": True}
            if is_sprt:
                summary["sprt"] = {"outcome": outcome, "llr": 3.0, "lower_bound": -2.944,
                                   "upper_bound": 2.944, "games_used": 400}
            return {"config": {"engine_a": __file__, "engine_b": __file__, "evaluators": {},
                               "depth": parsed.depth, "move_time_ms": parsed.move_time_ms,
                               "max_plies": 512, "own_book": False},
                    "summary": summary, "schedule": {"schedule_sha256": "s" + str(len(commands))}}

        position = {"id": "p", "fen": chess.STARTING_FEN, "best_move": "e2e4", "depth": 1}
        manifest = {"training": {"validation_identity": {}, "selection": {}}}
        args = self._args(root, candidate=root / "candidate.nnue", champion=root / "champion.nnue",
                          candidate_manifest=root / "cand.manifest.json",
                          champion_manifest=root / "champ.manifest.json",
                          short_games=2, long_games=2, short_depth=1, long_move_time_ms=10,
                          timeout_ms=1000, max_plies=512, seed=7,
                          champion_sprt=(0.0, 10.0), champion_sprt_games=100,
                          champion_sprt_tc="8+0.08",
                          champion_sprt_openings=root / "sprt_openings.epd",
                          **extra_args)
        for name in ("cand.manifest.json", "champ.manifest.json"):
            (root / name).write_text("{}")
        move = {"move": "e2e4"}
        mocks = {} if mocks is None else mocks
        with mock.patch.object(strength_gate, "verify_network_manifest", return_value=manifest), \
             mock.patch.object(strength_gate, "load_validation", return_value={"count": 1}), \
             mock.patch.object(strength_gate, "verify_parity_report", return_value={
                 "status": "pass", "required_coverage_satisfied": True, "binaries": {},
                 "engine": {}}) as v2_parity, \
             mock.patch.object(strength_gate, "verify_v3_parity_report",
                               return_value=V3_PARITY) as v3_parity, \
             mock.patch.object(strength_gate, "load_positions", return_value=[position]), \
             mock.patch.object(strength_gate, "probe", return_value=({}, {}, [move])), \
             mock.patch.object(strength_gate, "build_run_record", return_value={}) as run_record, \
             mock.patch.object(strength_gate.match, "candidate_metadata", return_value={"name": "n"}), \
             mock.patch.object(strength_gate.match, "run_match", side_effect=fake_run_match):
            report = strength_gate.run_gate(args)
        mocks.update(v2=v2_parity, v3=v3_parity, run_record=run_record)
        return report, commands

    def test_run_gate_sprt_stage_h1_promotes_and_records_flags(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            report, commands = self._run_gate_with_stubs(root, "H1")
            self.assertEqual(report["decision"], "promote", report["rejection_reasons"])
            self.assertEqual(len(commands), 5)
            sprt = commands[-1]
            for flag in ("--paired-openings", "--sprt=0.0,10.0"):
                self.assertIn(flag, sprt)
            self.assertEqual(sprt[sprt.index("--depth") + 1], "64")
            self.assertEqual(sprt[sprt.index("--tc") + 1], "8+0.08")
            self.assertEqual(sprt[sprt.index("--games") + 1], "100")
            self.assertEqual(sprt[sprt.index("--seed") + 1], "7")
            self.assertEqual(sprt[sprt.index("--engine-b-nnue-file") + 1],
                             str(root / "champion.nnue"))
            stage = report["sprt_champion"]
            self.assertEqual(stage["outcome"], "H1")
            self.assertEqual(stage["wdl"], {"wins": 6, "draws": 10, "losses": 4})
            self.assertEqual((stage["llr"], stage["games"]), (3.0, 400))
            self.assertEqual(report["config"]["champion_sprt"]["elo1"], 10.0)
            self.assertEqual(report["config"]["champion_sprt"]["alpha"], 0.05)
            self.assertTrue((root / "gate-sprt-champion.json").is_file())
            self.assertTrue((root / "gate-sprt-champion.pgn").is_file())
            written = json.loads((root / "gate.json").read_text())
            self.assertEqual(written["sprt_champion"]["outcome"], "H1")
            self.assertEqual(written["sprt_champion"]["result_path"],
                             str((root / "gate-sprt-champion.json").resolve()))

    def test_run_gate_passes_concurrency_to_every_match_stage(self):
        with tempfile.TemporaryDirectory() as directory:
            report, commands = self._run_gate_with_stubs(Path(directory), "H1", concurrency=3)
            self.assertEqual(len(commands), 5)
            for command in commands:
                self.assertEqual(command[command.index("--concurrency") + 1], "3")
            self.assertEqual(report["config"]["concurrency"], 3)
        with tempfile.TemporaryDirectory() as directory:
            report, commands = self._run_gate_with_stubs(Path(directory), "H1")
            self.assertFalse(any("--concurrency" in command for command in commands))
            self.assertNotIn("concurrency", report["config"])

    def test_v3_candidate_routes_parity_to_the_v3_verifier(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            helper = root / "nnue_v3_eval"
            helper.write_bytes(b"helper")
            mocks = {}
            report, commands = self._run_gate_with_stubs(
                root, "H1", candidate_bytes=V3_HEADER, mocks=mocks, v3_helper=helper,
                integration_binary=None, transition_binary=None)
            self.assertEqual(report["decision"], "promote", report.get("rejection_reasons"))
            self.assertEqual(len(commands), 5)
            mocks["v2"].assert_not_called()
            mocks["v3"].assert_called_once()
            self.assertEqual(mocks["v3"].call_args.kwargs,
                             {"helper_binary": helper, "engine_binary": Path(__file__)})
            parity = report["parity"]
            self.assertEqual(parity["format_version"], 3)
            self.assertEqual(parity["path"], str((root / "parity.json").resolve()))
            self.assertEqual(parity["report_sha256"], "d" * 64)
            self.assertEqual(parity["binaries"], {"v3_helper": {"path": "/h", "sha256": "h" * 64}})
            self.assertEqual(parity["float_vs_integer"]["forward"], "quantized")
            self.assertEqual(parity["engine"]["activation"]["build_identity"], "b" * 64)
            code = [path.name for path in mocks["run_record"].call_args.kwargs["code_paths"]]
            self.assertIn("parity_v3.py", code)

    def test_v1_v2_candidate_keeps_the_v2_verifier(self):
        with tempfile.TemporaryDirectory() as directory:
            mocks = {}
            report, _ = self._run_gate_with_stubs(Path(directory), "H1", mocks=mocks)
            mocks["v3"].assert_not_called()
            mocks["v2"].assert_called_once()
            self.assertEqual(set(report["parity"]), {"path", "sha256", "status", "binaries",
                                                     "engine", "required_coverage_satisfied"})
            code = [path.name for path in mocks["run_record"].call_args.kwargs["code_paths"]]
            self.assertNotIn("parity_v3.py", code)

    def test_main_requires_v2_helpers_only_for_v1_v2_candidates(self):
        from unittest import mock
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base = ["--engine", __file__, "--validation", "v.json", "--parity", "p.json",
                    "--output", str(root / "gate.json")]
            (root / "v3.nnue").write_bytes(V3_HEADER)
            (root / "v2.nnue").write_bytes(b"CHNNUE01" + (2).to_bytes(2, "little") + bytes(54))
            with mock.patch.object(strength_gate, "run_gate",
                                   return_value={"decision": "promote"}) as run_gate, \
                    mock.patch("sys.stdout"):
                self.assertEqual(strength_gate.main(
                    [*base, "--candidate", str(root / "v3.nnue"), "--v3-helper", "h"]), 0)
                self.assertIsNone(run_gate.call_args.args[0].integration_binary)
                for extra in ([], ["--integration-binary", "i", "--transition-binary", "t",
                                   "--v3-helper", "h"]):
                    with self.assertRaises(SystemExit) as raised, \
                            mock.patch("sys.stderr"):
                        strength_gate.main([*base, "--candidate", str(root / "v2.nnue"), *extra])
                    self.assertEqual(raised.exception.code, 2)
                self.assertEqual(run_gate.call_count, 1)

    def test_run_gate_sprt_stage_h0_rejects(self):
        with tempfile.TemporaryDirectory() as directory:
            report, _ = self._run_gate_with_stubs(Path(directory), "H0")
            self.assertEqual(report["decision"], "reject")
            self.assertTrue(any("accepted H0" in r for r in report["rejection_reasons"]))


if __name__ == "__main__":
    unittest.main()
