import hashlib
import json
import tempfile
import unittest
import chess.engine
from pathlib import Path

import chess

from training.nnue.diagnostics import (
    POSITIONS, _acceptable_root_moves, _api_invocation, _completed_analysis, _material_trajectory,
    _ranking_class, _score_record, _static_child_delta,
    _static_eval, _suite_provenance, load_diagnostics,
)


class NnueDiagnosticsTest(unittest.TestCase):
    def test_material_trajectory_replays_capture_exchange_from_black_root_pov(self):
        board = chess.Board("3rk3/8/5b2/2p5/3QK3/8/8/3R4 b - - 0 1")
        pv = [chess.Move.from_uci(move) for move in ("d8d4", "d1d4", "f6d4")]
        trajectory = _material_trajectory(board, pv)
        self.assertEqual([entry["captured_piece"] for entry in trajectory], ["Q", "r", "R"])
        self.assertEqual([entry["material_balance_change_root_pov"] for entry in trajectory],
                         [9, -5, 5])
        self.assertTrue(all("pawn_equivalents" in entry["material_units"]
                            for entry in trajectory))

    def test_material_trajectory_records_en_passant_capture_square(self):
        board = chess.Board("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 2")
        trajectory = _material_trajectory(board, [chess.Move.from_uci("e5d6")])
        self.assertEqual(trajectory[0]["captured_piece"], "p")
        self.assertEqual(trajectory[0]["capture_square"], "d5")
        self.assertTrue(trajectory[0]["en_passant"])
        self.assertEqual(trajectory[0]["material_balance_change_root_pov"], 1)

    def test_static_child_delta_aligns_odd_ply_score_to_root(self):
        parent = {"status": "available", "raw_score": 70, "units": "stockfish_internal_units",
                  "contract": "stockfish19-eval-v1"}
        child = {"status": "available", "raw_score": -30, "units": "stockfish_internal_units",
                 "contract": "stockfish19-eval-v1"}
        result = _static_child_delta(parent, child, chess.WHITE, chess.BLACK, chess.WHITE)
        self.assertEqual(result["status"], "available")
        self.assertEqual((result["parent_score_root_pov"], result["child_score_root_pov"]), (70, 30))
        self.assertEqual(result["delta_child_minus_parent"], -40)

    def test_static_delta_keeps_terminal_mate_and_draw_outside_numeric_comparisons(self):
        parent = {"status": "available", "raw_score": 10, "units": "cp", "contract": "x"}
        for terminal in (
            {"status": "terminal", "kind": "mate", "units": "mate_moves", "value": 0},
            {"status": "terminal", "kind": "draw", "units": "terminal_draw"},
        ):
            result = _static_child_delta(parent, terminal, chess.WHITE, chess.BLACK, chess.WHITE)
            self.assertEqual(result["status"], "not_comparable")
            self.assertEqual(result["child"]["kind"], terminal["kind"])
            self.assertNotIn("delta_child_minus_parent", result)

    def test_diagnostics_search_rejects_bound_and_secondary_pv_scores(self):
        class Protocol:
            def send_line(self, _line):
                pass

            def ping(self):
                pass

        class Engine:
            protocol = Protocol()

            def ping(self):
                pass

            def __init__(self, fields):
                self.fields = fields

            def analyse(self, *_args, **_kwargs):
                return {"depth": 2, "nodes": 10,
                        "pv": [chess.Move.from_uci("e2e4")],
                        "score": chess.engine.PovScore(chess.engine.Cp(12), chess.WHITE),
                        **self.fields}

        board = chess.Board()
        for fields, message in (({"lowerbound": True}, "bound"),
                                ({"upperbound": True}, "bound"),
                                ({"multipv": 2}, "secondary")):
            with self.subTest(fields=fields), self.assertRaisesRegex(ValueError, message):
                _completed_analysis(Engine(fields), board, 2, 1.0, "cp")

    def _run_fake_diagnostics(self, analysis_fallback=False, post_fallback=False):
        from unittest import mock
        from training.nnue import diagnostics
        from training.uci_activation import EvaluatorFallbackError
        cases = [{"id": f"c{i}", "fen": chess.STARTING_FEN, "depth": 2,
                  "acceptable_moves": ["e2e4"]} for i in (1, 2)]
        quit_calls = []

        class Engine:
            def __init__(self, path):
                self.path = path
            def configure(self, options): pass
            def ping(self): pass
            def quit(self): quit_calls.append(self.path)

        def analysis(engine, board, depth, timeout, units):
            return {"depth": depth, "nodes": 3, "pv": [chess.Move.from_uci("e2e4")],
                    "score": chess.engine.PovScore(chess.engine.Cp(10), chess.WHITE)}

        def post(engine, timeout=None):
            if post_fallback:
                raise EvaluatorFallbackError("post-run evaluator status is not healthy NNUE")
            return {"backend": "nnue", "fallback_evals": 0}

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            files = {name: root / name for name in ("net.nnue", "m.json", "classical", "teacher", "cases.epd")}
            for path in files.values():
                path.write_bytes(path.name.encode())
            def popen_uci(path, timeout=None):
                return Engine(path)
            with mock.patch.object(diagnostics, "verify_network_manifest", return_value={"checkpoint": {"sha256": "0" * 64}}), \
                 mock.patch.object(diagnostics, "load_diagnostics", return_value=cases), \
                 mock.patch.object(diagnostics, "_suite_provenance", return_value=({"path": "x"}, [])), \
                 mock.patch.object(diagnostics, "validate_artifact_paths"), \
                 mock.patch.object(diagnostics, "build_run_record", return_value={}), \
                 mock.patch.object(diagnostics, "verify_engine_activation", return_value={"status": "confirmed"}), \
                 mock.patch.object(diagnostics, "verify_no_runtime_fallback", side_effect=post), \
                 mock.patch.object(diagnostics, "_static_eval", return_value={"value": 1}), \
                 mock.patch.object(diagnostics, "_completed_analysis", side_effect=analysis), \
                 mock.patch.object(diagnostics, "_rank_root_moves", return_value=[]), \
                 mock.patch.object(diagnostics, "_acceptable_root_moves", return_value=["e2e4"]), \
                 mock.patch.object(chess.engine.SimpleEngine, "popen_uci", side_effect=popen_uci):
                if analysis_fallback:
                    # The NNUE engine is the first one analysed.
                    first = []
                    def completed(engine, board, depth, timeout, units):
                        first.append(engine) if not first else None
                        if engine is first[0]:
                            raise EvaluatorFallbackError("evaluator_status backend classical_fallback")
                        return analysis(engine, board, depth, timeout, units)
                    patcher = mock.patch.object(diagnostics, "_completed_analysis", side_effect=completed)
                    patcher.start(); self.addCleanup(patcher.stop)
                report = diagnostics.run_diagnostics(
                    files["net.nnue"], files["m.json"], files["classical"], files["teacher"],
                    root / "out.json", positions=files["cases.epd"])
            self.assertTrue((root / "out.json").is_file())
        return report, quit_calls

    def test_healthy_nnue_diagnostics_pass(self):
        report, quit_calls = self._run_fake_diagnostics()
        self.assertEqual(report["status"], "passed")
        self.assertIsNone(report["evaluator_fallback"])
        self.assertEqual(len(report["positions"]), 2)
        self.assertEqual(len(quit_calls), 3)

    def test_fallback_during_search_marks_report_contaminated_and_stops(self):
        report, quit_calls = self._run_fake_diagnostics(analysis_fallback=True)
        self.assertEqual(report["status"], "contaminated")
        self.assertEqual(report["evaluator_fallback"]["engine"], "nnue")
        self.assertEqual(len(report["positions"]), 1)
        self.assertEqual(len(quit_calls), 3)

    def test_fallback_found_only_post_case_marks_report_contaminated(self):
        report, _ = self._run_fake_diagnostics(post_fallback=True)
        self.assertEqual(report["status"], "contaminated")
        self.assertTrue(any("contaminated" in e for e in report["blocking_errors"]))

    def test_search_info_string_fallback_record_is_rejected(self):
        from training.uci_activation import EvaluatorFallbackError
        class Engine:
            protocol = type("P", (), {"send_line": lambda self, line: None})()
            def ping(self): pass
            def analyse(self, *a, **k):
                return {"depth": 2, "nodes": 10, "pv": [chess.Move.from_uci("e2e4")],
                        "score": chess.engine.PovScore(chess.engine.Cp(1), chess.WHITE),
                        "string": "evaluator_status backend classical_fallback fallback_evals 1"}
        with self.assertRaises(EvaluatorFallbackError):
            _completed_analysis(Engine(), chess.Board(), 2, 1.0, "cp")

    def test_managed_multipv_uci_option_is_not_configured(self):
        with tempfile.TemporaryDirectory() as temporary:
            engine_path = Path(temporary) / "engine.py"
            engine_path.write_text(
                "#!/usr/bin/env python3\nimport sys\n"
                "for raw in sys.stdin:\n"
                " line=raw.strip()\n"
                " if line=='uci':\n"
                "  print('id name managed-multipv'); print('option name MultiPV type spin default 1 min 1 max 8'); print('uciok', flush=True)\n"
                " elif line=='isready': print('readyok', flush=True)\n"
                " elif line.startswith('go depth '):\n"
                "  depth=line.split()[-1]; print(f'info depth {depth} nodes 1 score cp 0 pv a2a3', flush=True); print('bestmove a2a3', flush=True)\n"
                " elif line=='quit': break\n", encoding="utf-8")
            engine_path.chmod(0o755)
            engine = chess.engine.SimpleEngine.popen_uci(str(engine_path), timeout=2)
            try:
                self.assertIn("MultiPV", engine.options)
                with self.assertRaises(chess.engine.EngineError):
                    engine.configure({"MultiPV": 1})
                engine.configure({"Threads": 1} if "Threads" in engine.options else {})
                info = engine.analyse(chess.Board(), chess.engine.Limit(depth=2), multipv=1)
                self.assertEqual(info[0]["depth"] if isinstance(info, list) else info["depth"], 2)
            finally:
                engine.quit()

    def test_versioned_suite_covers_required_situations_and_both_colors(self):
        self.assertEqual(POSITIONS.name, "nnue_diagnostic_positions_v2.epd")
        positions = load_diagnostics()
        self.assertGreaterEqual(len(positions), 12)
        self.assertEqual({position["category"] for position in positions}, {
            "quiet_material_advantage", "poisoned_capture", "recapture",
            "hanging_piece_avoidance", "several_ply_material_change",
            "endgame_conversion",
        })
        self.assertEqual({position["side_to_move"] for position in positions}, {"white", "black"})
        for position in positions:
            board = chess.Board(position["fen"])
            self.assertIn(chess.Move.from_uci(position["best_move"]), board.legal_moves)
            self.assertIn(position["best_move"], position["acceptable_moves"])
            if position["category"] == "recapture":
                self.assertTrue(position["setup_moves"])
                captures = [chess.Move.from_uci(move) for move in position["acceptable_moves"]
                            if board.is_capture(chess.Move.from_uci(move))]
                self.assertTrue(captures)
                self.assertTrue(any(chess.square_name(move.to_square) ==
                                    position["previous_capture_square"] for move in captures))
            if position["category"] == "poisoned_capture":
                self.assertIsNotNone(position["avoid_move"])

    def test_suite_sidecar_binds_versions_and_custom_suite_stays_unknown(self):
        suite, inputs = _suite_provenance(POSITIONS, Path("/tmp/unused-report.json"))
        self.assertEqual((suite["version"], suite["kind"]),
                         (2, "nnue-diagnostic-suite-teacher-verification"))
        self.assertEqual(Path(suite["metadata_path"]).name, "nnue_diagnostic_positions_v2.json")
        self.assertTrue(any(Path(path).name == "nnue_diagnostic_positions_v2.json" for path in inputs))
        loss_suite, _ = _suite_provenance(
            Path(__file__).parents[2] / "tools/nnue_loss_regressions_v1.epd",
            Path("/tmp/unused-report.json"))
        self.assertEqual((loss_suite["version"], loss_suite["base_suite"]["version"]), (1, 2))
        with tempfile.TemporaryDirectory() as directory:
            custom = Path(directory) / "custom.epd"
            custom.write_text("custom fixture\n", encoding="utf-8")
            unknown, no_inputs = _suite_provenance(custom, Path(directory) / "out.json")
            self.assertEqual((unknown["version"], unknown["kind"]), ("unknown", "unknown"))
            self.assertEqual(no_inputs, [])

    def test_suite_source_pgn_is_resolved_verified_and_included_as_input(self):
        suite, inputs = _suite_provenance(
            Path(__file__).parents[2] / "tools/nnue_loss_regressions_v1.epd",
            Path("/tmp/unused-report.json"))
        source = suite["source_pgn"]
        self.assertTrue(Path(source["path"]).is_absolute())
        self.assertIn(Path(source["path"]), inputs)
        self.assertEqual(source["verification"], "verified_local")
        self.assertEqual(source["sha256"], source["declared_sha256"])

    def test_source_pgn_hash_mismatch_fails_before_any_output_replacement(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            epd = root / "suite.epd"
            epd.write_text("fixture epd\n", encoding="utf-8")
            source = root / "history.pgn"
            original_bytes = b"preserved history\n"
            source.write_bytes(original_bytes)
            metadata = {"suite_version": 3, "kind": "fixture",
                        "suite": {"path": "suite.epd",
                                  "sha256": hashlib.sha256(epd.read_bytes()).hexdigest()},
                        "source_pgn": {"path": "history.pgn", "sha256": "0" * 64}}
            epd.with_suffix(".json").write_text(json.dumps(metadata), encoding="utf-8")
            output = root / "report.json"
            with self.assertRaisesRegex(ValueError, "source-PGN checksum"):
                _suite_provenance(epd, output)
            self.assertEqual(source.read_bytes(), original_bytes)
            self.assertFalse(output.exists())

    def test_source_pgn_symlink_output_alias_is_rejected_and_bytes_survive(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            epd = root / "suite.epd"
            epd.write_text("fixture epd\n", encoding="utf-8")
            source = root / "history.pgn"
            original_bytes = b"historical source bytes\n"
            source.write_bytes(original_bytes)
            epd.with_suffix(".json").write_text(json.dumps({
                "suite_version": 3, "kind": "fixture",
                "suite": {"path": "suite.epd",
                          "sha256": hashlib.sha256(epd.read_bytes()).hexdigest()},
                "source_pgn": {"path": "history.pgn",
                               "sha256": hashlib.sha256(original_bytes).hexdigest()},
            }), encoding="utf-8")
            alias = root / "output-alias.json"
            alias.symlink_to(source)
            with self.assertRaisesRegex(ValueError, "collides with input"):
                _suite_provenance(epd, alias)
            self.assertEqual(source.read_bytes(), original_bytes)

    def test_missing_source_pgn_remains_identity_only(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            epd = root / "suite.epd"
            epd.write_text("fixture epd\n", encoding="utf-8")
            metadata = {"suite_version": 3, "kind": "fixture",
                        "suite": {"path": "suite.epd",
                                  "sha256": hashlib.sha256(epd.read_bytes()).hexdigest()},
                        "source_pgn": {"path": "missing/history.pgn", "sha256": "a" * 64}}
            epd.with_suffix(".json").write_text(json.dumps(metadata), encoding="utf-8")
            suite, inputs = _suite_provenance(epd, root / "report.json")
            source = suite["source_pgn"]
            self.assertEqual(source["verification"], "identity_only")
            self.assertIsNone(source["verified_sha256"])
            self.assertIn(Path(source["path"]), inputs)

    def test_direct_api_invocation_reconstructs_only_diagnostics_arguments(self):
        argv = _api_invocation(Path("n.nnue"), Path("n.json"), Path("engine"),
                               Path("teacher"), Path("report.json"), Path("suite.epd"),
                               depth=5, timeout_ms=1234)
        self.assertEqual(argv[0], "training.nnue.diagnostics.run_diagnostics")
        self.assertIn("--candidate", argv)
        self.assertEqual(argv[argv.index("--depth") + 1], "5")
        self.assertNotIn("pytest", " ".join(argv))

    def test_suite_rejects_illegal_reference_move(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.epd"
            path.write_text(
                '4k3/8/8/8/8/8/Q7/4K3 w - - 0 1; id "bad"; category "quiet_material_advantage"; bm a2a8; depth 4;\n'
                '4k3/8/8/8/8/8/Q7/4K3 b - - 0 1; id "b"; category "quiet_material_advantage"; bm a8a2; depth 4;\n'
            )
            with self.assertRaisesRegex(ValueError, "illegal reference move"):
                load_diagnostics(path)

    def test_recapture_category_requires_final_setup_move_to_be_capture(self):
        text = POSITIONS.read_text(encoding="utf-8")
        original = next(line for line in text.splitlines() if 'id "recapture_white"' in line)
        invalid = ('4k3/8/8/8/4r3/3P4/8/4K3 w - - 1 2; id "recapture_quiet"; '
                   'category "recapture"; bm d3e4; '
                   'start "4k3/8/8/4r3/8/3P4/8/4K3 b - - 0 1"; '
                   'setup "e5e4"; depth 4;')
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "quiet-setup.epd"
            path.write_text(text.replace(original, invalid), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "replayed prior capture"):
                load_diagnostics(path)

    def test_en_passant_setup_recapture_targets_the_landing_square(self):
        text = POSITIONS.read_text(encoding="utf-8")
        original = next(line for line in text.splitlines() if 'id "recapture_white"' in line)
        ep = ('4k3/4p3/3P4/8/8/8/8/4K3 b - - 0 2; id "recapture_ep"; '
              'category "recapture"; bm e7d6; '
              'start "4k3/4p3/8/3pP3/8/8/8/4K3 w - d6 0 2"; '
              'setup "e5d6"; depth 4;')
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ep-recapture.epd"
            path.write_text(text.replace(original, ep), encoding="utf-8")
            recapture = next(item for item in load_diagnostics(path)
                             if item["id"] == "recapture_ep")
            self.assertEqual(recapture["previous_capture_square"], "d6")

    def test_terminal_search_children_keep_draw_and_mate_units_separate(self):
        class NoSearch:
            def analyse(self, *_args, **_kwargs):
                raise AssertionError("terminal nodes must not start a search")

        mate = chess.Board("7k/6Q1/6K1/8/8/8/8/8 b - - 0 1")
        info = _completed_analysis(NoSearch(), mate, 3, 1.0, "classical_centipawns")
        self.assertEqual((info["terminal"], info["depth"], info["nodes"]),
                         ("checkmate", 0, 0))
        self.assertEqual(_score_record(chess.engine.Mate(2), "classical_centipawns"),
                         {"kind": "mate", "mate_in_moves": 2, "winner": "root",
                          "mate_distance_origin": "scored_position", "units": "mate_moves"})
        draw = chess.Board("7k/8/8/8/8/8/8/K7 w - - 0 1")
        info = _completed_analysis(NoSearch(), draw, 3, 1.0, "classical_centipawns")
        self.assertEqual((info["terminal"], info["depth"], info["nodes"]), ("draw", 0, 0))

    def test_teacher_tolerance_keeps_winning_and_losing_mates_out_of_centipawns(self):
        winning = [
            {"move": "a1a2", "score": {"kind": "mate", "mate_in_moves": 7,
             "winner": "root", "mate_distance_origin": "child_position"}},
            {"move": "a1b1", "score": {"kind": "raw_score", "value": 30000}},
            {"move": "a1c1", "score": {"kind": "mate", "mate_in_moves": 2,
             "winner": "root", "mate_distance_origin": "child_position"}},
        ]
        for row in winning:
            category, key = _ranking_class(row["score"])
            row.update(_ranking_class=category, _ordering_value=row["score"].get("value"),
                       _ranking_key=key)
        self.assertEqual(_acceptable_root_moves(winning), ["a1a2", "a1c1"])
        self.assertEqual(winning[0]["score"]["mate_distance_origin"], "child_position")

        losing = [
            {"move": "b1b2", "score": {"kind": "mate", "mate_in_moves": -3,
             "winner": "opponent", "mate_distance_origin": "child_position"}},
            {"move": "b1c2", "score": {"kind": "mate", "mate_in_moves": -7,
             "winner": "opponent", "mate_distance_origin": "child_position"}},
        ]
        for row in losing:
            category, key = _ranking_class(row["score"])
            row.update(_ranking_class=category, _ordering_value=None, _ranking_key=key)
        losing.sort(key=lambda row: row["_ranking_key"], reverse=True)
        self.assertEqual(_acceptable_root_moves(losing), ["b1c2"])

    def test_teacher_tolerance_numeric_draws_only_compare_as_numeric(self):
        ranking = [
            {"move": "e2e4", "score": {"kind": "draw", "value": 0}},
            {"move": "d2d4", "score": {"kind": "raw_score", "value": -20}},
            {"move": "g1f3", "score": {"kind": "mate", "mate_in_moves": 1,
             "winner": "opponent", "mate_distance_origin": "child_position"}},
        ]
        for row in ranking:
            category, key = _ranking_class(row["score"])
            row.update(_ranking_class=category,
                       _ordering_value=row["score"].get("value"), _ranking_key=key)
        ranking.sort(key=lambda row: row["_ranking_key"], reverse=True)
        self.assertEqual(_acceptable_root_moves(ranking, tolerance_cp=20), ["e2e4", "d2d4"])

    def test_terminal_static_evaluation_is_classified_without_engine_command(self):
        class NoEngine:
            @property
            def protocol(self):
                raise AssertionError("terminal positions must not issue eval commands")

        mate = chess.Board("7k/6Q1/6K1/8/8/8/8/8 b - - 0 1")
        self.assertEqual(_static_eval(NoEngine(), mate, 1.0), {
            "status": "terminal", "kind": "mate", "units": "mate_moves",
            "value": 0, "perspective": "side_to_move", "reason": "1-0",
        })
        draw = chess.Board("7k/8/8/8/8/8/8/K7 w - - 0 1")
        self.assertEqual(_static_eval(NoEngine(), draw, 1.0), {
            "status": "terminal", "kind": "draw", "units": "terminal_draw",
            "reason": "1/2-1/2", "perspective": "side_to_move",
        })


if __name__ == "__main__":
    unittest.main()
