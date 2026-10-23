import contextlib
import hashlib
import io
import importlib.util
import json
import math
import os
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path

from training.nnue.format import FEATURE_COUNT

ROOT = Path(__file__).parents[2]
spec = importlib.util.spec_from_file_location("match", ROOT / "training/match.py")
match = importlib.util.module_from_spec(spec)
spec.loader.exec_module(match)


class MatchHelpersTest(unittest.TestCase):
    def test_per_side_networks_leave_classical_opponent_unconfigured(self):
        args = match.build_parser().parse_args([
            "--engine-a", "a", "--engine-b", "b", "--engine-a-nnue-file", "candidate.nnue",
        ])
        chess, engine, pgn = fake_runtime(["e2e4"])
        old_activation = match._activation
        match._activation = lambda _engine, network, _timeout: {"status": "confirmed" if network else "legacy/unconfirmed-classical",
                                                      "evaluator": "nnue" if network else "classical"}
        try:
            result = match.run_game(chess, engine, pgn, Path("a"), Path("b"),
                                    1, False, args)
        finally:
            match._activation = old_activation
        self.assertFalse(result["crash"])
        self.assertEqual(engine.configured, [
            {"NNUEFile": str(Path("candidate.nnue").resolve())},
        ])

    def test_classical_side_clears_a_default_network(self):
        # An engine that declares NNUEFile may start on a default network, so
        # the classical side must request classical explicitly.
        args = match.build_parser().parse_args([
            "--engine-a", "a", "--engine-b", "b", "--engine-a-nnue-file", "candidate.nnue",
        ])
        chess, engine, pgn = fake_runtime(["e2e4"], engine_options=("NNUEFile",))
        old_activation = match._activation
        match._activation = lambda _engine, network, _timeout: {"status": "confirmed" if network else "legacy/unconfirmed-classical",
                                                      "evaluator": "nnue" if network else "classical"}
        try:
            result = match.run_game(chess, engine, pgn, Path("a"), Path("b"),
                                    1, False, args)
        finally:
            match._activation = old_activation
        self.assertFalse(result["crash"])
        self.assertCountEqual(engine.configured, [
            {"NNUEFile": str(Path("candidate.nnue").resolve())},
            {"NNUEFile": ""},
        ])

    def test_illegal_move_is_recorded_separately_from_crash(self):
        args = match.build_parser().parse_args(["--engine-a", "a", "--engine-b", "b"])
        chess, engine, pgn = fake_runtime(["illegal"])
        result = match.run_game(chess, engine, pgn, Path("a"), Path("b"),
                                1, True, args)
        self.assertTrue(result["illegal_move"])
        self.assertFalse(result["crash"])

    def test_elo_properties_and_finite_extremes(self):
        self.assertEqual(match.score_to_elo(.50, 100), 0.0)
        self.assertEqual(round(match.score_to_elo(.55, 100)), 35)
        self.assertLess(match.score_to_elo(0, 100), 0)
        self.assertGreater(match.score_to_elo(1, 100), 0)
        self.assertTrue(all(map(lambda x: abs(x) < float("inf"), match.elo_interval(1, 2))))

    def test_paired_elo_uses_continuous_add_half_for_fractional_and_zero_scores(self):
        convert = match.paired_score_to_elo
        lower, point, upper = convert(0.0, 2), convert(0.25, 2), convert(0.9603, 2)
        self.assertAlmostEqual(lower, -279.588, places=2)
        self.assertLess(lower, point)
        self.assertLess(point, upper)
        self.assertAlmostEqual(convert(0.5, 2), 0.0)
        self.assertLess(convert(0.2, 2), convert(0.3, 2))

    def test_paired_elo_rejects_invalid_score_or_cluster_count(self):
        with self.assertRaises(ValueError):
            match.paired_score_to_elo(-0.01, 2)
        with self.assertRaises(ValueError):
            match.paired_score_to_elo(0.5, 0)

    def test_openings_ignore_comments_and_validate_in_order(self):
        class Board:
            def __init__(self, fen):
                self._fen = fen

            def is_valid(self):
                return True

            def fen(self):
                return self._fen

        fake = types.SimpleNamespace(Board=Board)
        old = sys.modules.get("chess")
        sys.modules["chess"] = fake
        try:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8") as f:
                f.write("# comment\n\nfen-a; id a;\nfen-b\n")
                f.flush()
                self.assertEqual(match.load_opening_fens(Path(f.name)), ["fen-a", "fen-b"])
        finally:
            if old is None:
                sys.modules.pop("chess", None)
            else:
                sys.modules["chess"] = old

    def test_openings_are_canonicalized_and_invalid_positions_rejected(self):
        import chess

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "openings.epd"
            start = chess.STARTING_FEN
            path.write_text(f"{start.replace(' ', '  ')}; id spaced;\n"
                            f"{start.rsplit(' ', 2)[0]}; id abbreviated;\n",
                            encoding="utf-8")
            self.assertEqual(match.load_opening_fens(path), [start, start])

            path.write_text("8/8/8/8/8/8/8/4K3 w - - 0 1; id missing-king;\n",
                            encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "invalid position on line 1"):
                match.load_opening_fens(path)

    def test_seeded_openings_are_reproducible(self):
        self.assertEqual(match.select_openings(["a", "b", "c"], 20, 7),
                         match.select_openings(["a", "b", "c"], 20, 7))

    def test_paired_openings_play_each_position_with_both_colors(self):
        schedule = match.select_paired_schedule(["a", "b", "c"], 6, 7)
        self.assertEqual(schedule, match.select_paired_schedule(["a", "b", "c"], 6, 7))
        for first, second in zip(schedule[::2], schedule[1::2]):
            self.assertEqual(first[0], second[0])
            self.assertNotEqual(first[1], second[1])
        with self.assertRaisesRegex(ValueError, "even"):
            match.select_paired_schedule(["a"], 3, 7)

    def test_paired_schedule_cycles_pool_before_repeating_an_opening(self):
        schedule = match.select_paired_schedule(["a", "b", "c"], 10, 7)
        pairs = [schedule[index][0] for index in range(0, len(schedule), 2)]
        self.assertEqual(len(set(pairs[:3])), 3)
        self.assertEqual(len(set(pairs[3:])), 2)
        self.assertEqual(pairs, [item[0] for item in
                                 match.select_paired_schedule(["a", "b", "c"], 10, 7)[::2]])

    def test_paired_uncertainty_uses_opening_clusters_not_games(self):
        import chess

        openings = [
            chess.Board("7k/8/8/8/8/8/8/KR6 w - - 0 1").fen(),
            chess.Board("7k/8/8/8/8/8/8/K1R5 w - - 0 1").fen(),
            chess.Board("7k/8/8/8/8/8/8/K2R4 w - - 0 1").fen(),
            chess.Board("7k/8/8/8/8/8/8/K3R3 w - - 0 1").fen(),
        ]
        games = []
        for index in range(10):
            opening = openings[index % 4]
            games.extend([
                {"OpeningFEN": opening, "white": "engine-a", "result": "0-1"},
                {"OpeningFEN": opening, "white": "engine-b", "result": "1-0"},
            ])
        stats = match.paired_opening_statistics(games)
        self.assertEqual(stats["pair_count"], 10)
        self.assertEqual(stats["unique_opening_pairs"], 4)
        self.assertEqual(stats["repeated_opening_pairs"], 6)
        self.assertEqual(stats["independent_cluster_count"], 4)
        self.assertEqual(stats["opening_cluster_candidate_score"], 0.0)
        self.assertEqual(stats["cluster_score_95_interval"][0], 0.0)
        self.assertGreater(stats["cluster_score_95_interval"][1], 0.0)

    def test_paired_uncertainty_groups_canonically_equivalent_fens(self):
        import chess

        fen = chess.STARTING_FEN
        abbreviated = fen.rsplit(" ", 2)[0]
        games = [
            {"OpeningFEN": fen, "white": "engine-a", "result": "1-0"},
            {"OpeningFEN": fen, "white": "engine-b", "result": "0-1"},
            {"OpeningFEN": abbreviated, "white": "engine-a", "result": "1-0"},
            {"OpeningFEN": abbreviated, "white": "engine-b", "result": "0-1"},
        ]
        stats = match.paired_opening_statistics(games)
        self.assertEqual(stats["pair_count"], 2)
        self.assertEqual(stats["unique_opening_pairs"], 1)
        self.assertEqual(stats["repeated_opening_pairs"], 1)
        self.assertEqual(stats["independent_cluster_count"], 1)

    def test_paired_statistics_reject_nonpaired_games(self):
        import chess

        with self.assertRaisesRegex(ValueError, "share an opening"):
            match.paired_opening_statistics([
                {"OpeningFEN": chess.STARTING_FEN, "white": "engine-a", "result": "1-0"},
                {"OpeningFEN": chess.Board("7k/8/8/8/8/8/8/KR6 w - - 0 1").fen(),
                 "white": "engine-b", "result": "0-1"},
            ])

    def test_seeded_openings_and_colors_are_deterministic_and_independent(self):
        colors = match.select_color_assignments(20, 7)
        self.assertEqual(colors, match.select_color_assignments(20, 7))
        self.assertEqual(colors, match.select_color_assignments(20, 7))
        self.assertEqual(colors, match.select_color_assignments(20, 7))
        self.assertNotEqual(match.select_openings(["a"], 20, 7),
                            match.select_openings(["a", "b", "c"], 20, 7))
        self.assertEqual(colors, match.select_color_assignments(20, 7))

    def test_malformed_opening_fen_has_line_number(self):
        class BadChess:
            @staticmethod
            def Board(fen):
                raise ValueError("bad")
        old = sys.modules.get("chess")
        sys.modules["chess"] = BadChess
        try:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8") as f:
                f.write("not-a-fen\n")
                f.flush()
                with self.assertRaisesRegex(ValueError, "line 1"):
                    match.load_opening_fens(Path(f.name))
        finally:
            if old is None:
                sys.modules.pop("chess", None)
            else:
                sys.modules["chess"] = old

    def test_parser_keeps_smoke_defaults_and_accepts_book_flags(self):
        args = match.build_parser().parse_args(["--engine-a", "a", "--engine-b", "b",
                                                 "--own-book", "true", "--book-file", "x"])
        self.assertEqual((args.games, args.depth, args.own_book, args.book_file), (2, 3, "true", Path("x")))

    def test_run_match_configures_and_records_verified_nnue_candidate(self):
        old = match.load_dependencies
        runtime = fake_runtime(["e2e4"], outcomes_after=1)
        old_chess = sys.modules.get("chess")
        sys.modules["chess"] = runtime[0]
        match.load_dependencies = lambda: runtime
        try:
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                engine = root / "engine"
                engine.write_text("engine", encoding="utf-8")
                network = root / "candidate.nnue"
                checkpoint = root / "selected.pt"
                dataset_manifest = root / "dataset.manifest.json"
                manifest = root / "candidate.manifest.json"
                training_config = {"seed": 0, "epochs": 1, "feature_count": FEATURE_COUNT,
                                   "accumulator_size": 1, "hidden_size": 1}
                dataset_manifest.write_text(json.dumps({"score_contract": {"target_scale": 0.01}}), encoding="utf-8")
                dataset_hash = hashlib.sha256(dataset_manifest.read_bytes()).hexdigest()
                config_hash = hashlib.sha256(json.dumps(training_config, sort_keys=True,
                                                          separators=(",", ":")).encode()).hexdigest()
                evaluation_config = {"metric_version": 2}
                validation_identity = {
                    "config_sha256": config_hash,
                    "validation_dataset_sha256": "a" * 64,
                    "count": 1,
                    "metric_version": 2,
                    "evaluation_config": evaluation_config,
                    "evaluation_config_sha256": hashlib.sha256(json.dumps(
                        evaluation_config, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
                    "epoch": 1,
                }
                selection = {"epoch": 1, "criterion": "mse",
                             "history": [{"epoch": 1, "validation": {"count": 1}}]}
                import torch
                from training.nnue.export import export_checkpoint
                from training.nnue.model import NnueModel
                model = NnueModel(FEATURE_COUNT, 1, 1)
                torch.save({"epoch": 1, "config": training_config,
                            "dataset_manifest_sha256": dataset_hash,
                            "model_state_dict": model.state_dict(),
                            "metadata": {"dataset_manifest": str(dataset_manifest),
                                         "dataset_manifest_sha256": dataset_hash,
                                         "dataset_target_scale": 0.01,
                                         "training_config": training_config,
                                         "validation_identity": validation_identity,
                                         "selection": selection}}, checkpoint)
                export_checkpoint(checkpoint, network, manifest,
                                  transformer_scale=0.25, dense_scale=0.25,
                                  output_scale=100.0)
                output = root / "match.json"
                pgn = root / "match.pgn"
                args = match.build_parser().parse_args([
                    "--engine-a", str(engine), "--engine-b", str(engine),
                    "--games", "2", "--max-plies", "2",
                    "--nnue-file", str(network), "--nnue-manifest", str(manifest),
                    "--output", str(output), "--pgn", str(pgn),
                ])
                old_activation = match._activation
                match._activation = lambda _engine, network, _timeout: {"status": "confirmed",
                                                              "evaluator": "nnue" if network else "classical",
                                                              "network_path": str(network.resolve()) if network else None,
                                                              "network_sha256": hashlib.sha256(network.read_bytes()).hexdigest() if network else None}
                try:
                    match.run_match(args)
                finally:
                    match._activation = old_activation

                payload = json.loads(output.read_text(encoding="utf-8"))
                evaluator = payload["config"]["evaluator"]
                self.assertEqual(evaluator["name"], "nnue")
                self.assertEqual(evaluator["nnue"], str(network.resolve()))
                self.assertEqual(evaluator["manifest_path"], str(manifest.resolve()))
                self.assertEqual(
                    evaluator["manifest_sha256"],
                    hashlib.sha256(manifest.read_bytes()).hexdigest(),
                )
                self.assertEqual(
                    evaluator["network_sha256"],
                    hashlib.sha256(network.read_bytes()).hexdigest(),
                )
                self.assertEqual(evaluator["output_scale"], 100.0)
                self.assertEqual(evaluator["feature_layout_id"], 1)
                self.assertEqual(runtime[1].configured, [
                    {"NNUEFile": str(network.resolve())},
                    {"NNUEFile": str(network.resolve())},
                    {"NNUEFile": str(network.resolve())},
                    {"NNUEFile": str(network.resolve())},
                ])
        finally:
            match.load_dependencies = old
            if old_chess is None:
                sys.modules.pop("chess", None)
            else:
                sys.modules["chess"] = old_chess

    def test_run_game_records_replayable_opening_headers(self):
        chess, engine, pgn = fake_runtime(["e2e4"], initial_fen="custom-fen")
        args = match.build_parser().parse_args(["--engine-a", "a", "--engine-b", "b", "--max-plies", "1"])
        result = match.run_game(chess, engine, pgn, Path("a"), Path("b"), 1, True, args, "custom-fen")
        self.assertIn('[SetUp "1"]', result["pgn"])
        self.assertIn('[FEN "custom-fen"]', result["pgn"])
        self.assertIn('[OpeningFEN "custom-fen"]', result["pgn"])
        self.assertEqual(result["OpeningFEN"], "custom-fen")
        self.assertEqual(chess.boards[0]._fen, "custom-fen")

    def test_run_game_rejects_illegal_move_and_records_termination(self):
        chess, engine, pgn = fake_runtime(["illegal"])
        args = match.build_parser().parse_args(["--engine-a", "a", "--engine-b", "b"])
        result = match.run_game(chess, engine, pgn, Path("a"), Path("b"), 1, True, args)
        self.assertTrue(result["illegal_move"])
        self.assertEqual(result["termination"], "illegal move")

    def test_run_game_records_time_forfeit_and_book_options(self):
        chess, engine, pgn = fake_runtime(["e2e4"], play_error=match.TimeForfeit("slow"))
        args = match.build_parser().parse_args(["--engine-a", "a", "--engine-b", "b", "--own-book", "true", "--book-file", "book"])
        result = match.run_game(chess, engine, pgn, Path("a"), Path("b"), 1, True, args)
        self.assertTrue(result["time_forfeit"])
        self.assertEqual(engine.configured, [{"OwnBook": True, "BookFile": "book"}, {"OwnBook": True, "BookFile": "book"}])

    def test_tc_parses_and_excludes_move_time(self):
        parser = match.build_parser()
        args = parser.parse_args(["--engine-a", "a", "--engine-b", "b", "--tc", "8+0.08"])
        self.assertEqual(args.tc, (8.0, 0.08))
        self.assertIsNone(args.move_time_ms)
        self.assertEqual(parser.parse_args(["--engine-a", "a", "--engine-b", "b", "--tc", "5"]).tc, (5.0, 0.0))
        with self.assertRaises(SystemExit):
            parser.parse_args(["--engine-a", "a", "--engine-b", "b", "--tc", "8+0.08", "--move-time-ms", "100"])
        with self.assertRaises(SystemExit):
            parser.parse_args(["--engine-a", "a", "--engine-b", "b", "--tc", "x+1"])

    def test_tc_game_passes_clocks_and_adds_increment(self):
        chess, engine, pgn = fake_runtime(["e2e4"])
        limits = []
        original_limit = engine.Limit
        engine.Limit = lambda **kwargs: limits.append(kwargs) or original_limit(**kwargs)
        args = match.build_parser().parse_args(
            ["--engine-a", "a", "--engine-b", "b", "--max-plies", "2", "--tc", "8+0.08"])
        result = match.run_game(chess, engine, pgn, Path("a"), Path("b"), 1, True, args)
        self.assertFalse(result["time_forfeit"])
        self.assertEqual(len(limits), 2)
        self.assertEqual(limits[0]["depth"], 3)
        self.assertEqual(limits[0]["white_clock"], 8.0)
        self.assertEqual(limits[0]["black_inc"], 0.08)
        self.assertNotIn("time", limits[0])
        # White spent a few microseconds and received the increment back.
        self.assertGreater(limits[1]["white_clock"], 8.0)
        self.assertLessEqual(limits[1]["white_clock"], 8.08)

    def test_tc_game_records_time_forfeit_when_clock_runs_out(self):
        chess, engine, pgn = fake_runtime(["e2e4"])
        now = [0.0]
        original_play = engine.SimpleEngine.popen_uci
        def slow_popen(path, timeout):
            value = original_play(path, timeout)
            plain = value.play
            def play(board, limit):
                now[0] += 2.0
                return plain(board, limit)
            value.play = play
            return value
        engine.SimpleEngine.popen_uci = staticmethod(slow_popen)
        args = match.build_parser().parse_args(
            ["--engine-a", "a", "--engine-b", "b", "--max-plies", "4", "--tc", "1+0"])
        real = match.time.monotonic
        match.time.monotonic = lambda: now[0]
        try:
            result = match.run_game(chess, engine, pgn, Path("a"), Path("b"), 1, True, args)
        finally:
            match.time.monotonic = real
        self.assertTrue(result["time_forfeit"])
        self.assertEqual(result["termination"], "time forfeit")
        self.assertFalse(result["crash"])

    def test_book_options_are_omitted_when_unsupplied(self):
        engine = types.SimpleNamespace(configure=lambda options: self.fail("book options should be omitted"))
        args = match.build_parser().parse_args(["--engine-a", "a", "--engine-b", "b"])
        match.configure_engine(engine, args)

    def test_run_match_reports_missing_openings_as_system_exit(self):
        old = match.load_dependencies
        match.load_dependencies = lambda: fake_runtime([])
        try:
            args = match.build_parser().parse_args(["--engine-a", __file__, "--engine-b", __file__, "--openings", "/no/such/openings"])
            with self.assertRaisesRegex(SystemExit, "cannot read openings"):
                match.run_match(args)
        finally:
            match.load_dependencies = old

    def test_run_match_reports_invalid_utf8_openings_as_system_exit(self):
        old = match.load_dependencies
        match.load_dependencies = lambda: fake_runtime([])
        try:
            with tempfile.NamedTemporaryFile() as opening:
                opening.write(b"\xff\xfe\n")
                opening.flush()
                args = match.build_parser().parse_args(["--engine-a", __file__, "--engine-b", __file__, "--openings", opening.name])
                with self.assertRaisesRegex(SystemExit, "cannot read openings"):
                    match.run_match(args)
        finally:
            match.load_dependencies = old

    def test_run_match_reports_invalid_openings_as_system_exit(self):
        old = match.load_dependencies
        old_chess = sys.modules.get("chess")
        class BadChess:
            @staticmethod
            def Board(fen):
                raise ValueError("bad")
        sys.modules["chess"] = BadChess
        match.load_dependencies = lambda: fake_runtime([])
        try:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8") as opening:
                opening.write("not-a-fen\n")
                opening.flush()
                args = match.build_parser().parse_args(["--engine-a", __file__, "--engine-b", __file__, "--openings", opening.name])
                with self.assertRaisesRegex(SystemExit, r"cannot read openings: .*invalid position on line 1"):
                    match.run_match(args)
        finally:
            match.load_dependencies = old
            if old_chess is None:
                sys.modules.pop("chess", None)
            else:
                sys.modules["chess"] = old_chess

    def test_run_match_reports_empty_openings_as_system_exit(self):
        old = match.load_dependencies
        runtime = fake_runtime([])
        old_chess = sys.modules.get("chess")
        sys.modules["chess"] = runtime[0]
        match.load_dependencies = lambda: fake_runtime([])
        try:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8") as opening:
                opening.write("# comment\n\n")
                opening.flush()
                args = match.build_parser().parse_args(["--engine-a", __file__, "--engine-b", __file__, "--openings", opening.name])
                with self.assertRaisesRegex(SystemExit, r"cannot read openings: .*contains no FENs"):
                    match.run_match(args)
        finally:
            match.load_dependencies = old
            if old_chess is None:
                sys.modules.pop("chess", None)
            else:
                sys.modules["chess"] = old_chess

    def test_run_match_writes_manifest_and_pgn(self):
        old = match.load_dependencies
        runtime = fake_runtime(["e2e4", "e7e5"], outcomes_after=2)
        old_chess = sys.modules.get("chess")
        sys.modules["chess"] = runtime[0]
        match.load_dependencies = lambda: runtime
        try:
            with tempfile.TemporaryDirectory() as directory:
                opening = Path(directory) / "openings.epd"
                opening.write_text("startpos; id a;\nstartpos; id b;\n", encoding="utf-8")
                output, pgn = Path(directory) / "result.json", Path(directory) / "result.pgn"
                args = match.build_parser().parse_args(["--engine-a", __file__, "--engine-b", __file__, "--games", "2", "--seed", "7", "--openings", str(opening), "--paired-openings", "--output", str(output), "--pgn", str(pgn), "--own-book", "true", "--book-file", "book", "--opponent-elo", "1500"])
                match.run_match(args)
                payload = json.loads(output.read_text(encoding="utf-8"))
                self.assertEqual(payload["run_record"]["tool"], "training.match")
                self.assertEqual(payload["run_record"]["invocation"]["source"], "reconstructed")
                self.assertIn("seed", payload["run_record"]["config"])
                self.assertIn(str((ROOT / "training/match.py").resolve()),
                              payload["run_record"]["code"])
                self.assertEqual(payload["run_record"]["inputs"]["openings"]["sha256"],
                                 hashlib.sha256(opening.read_bytes()).hexdigest())
                self.assertEqual(payload["config"]["engine_a"], __file__)
                self.assertEqual(payload["config"]["engine_b"], __file__)
                self.assertEqual(payload["config"]["depth"], 3)
                self.assertEqual(payload["config"]["openings"], str(opening))
                self.assertTrue(payload["config"]["paired_openings"])
                self.assertEqual(payload["config"]["seed"], 7)
                self.assertEqual(payload["config"]["own_book"], "true")
                self.assertEqual(payload["config"]["book_file"], "book")
                self.assertEqual(payload["config"]["evaluator"]["name"], "classical")
                self.assertEqual(payload["config"]["evaluator"], {"name": "classical"})
                self.assertEqual(payload["config"]["resource_limits"]["depth"], 3)
                self.assertIn("hardware", payload["config"])
                self.assertEqual(payload["config"]["engine_a_identity"]["name"], "chess-engine")
                self.assertEqual(payload["config"]["engine_a_identity"]["version"], "unknown")
                self.assertEqual(payload["config"]["engine_a_identity"]["path"], __file__)
                self.assertEqual(len(payload["games"]), 2)
                self.assertEqual(payload["games"][0]["OpeningFEN"], payload["games"][1]["OpeningFEN"])
                self.assertNotEqual(payload["games"][0]["white"], payload["games"][1]["white"])
                self.assertEqual(payload["summary"]["results"], ["1/2-1/2", "1/2-1/2"])
                self.assertEqual(payload["summary"]["crashes"], 0)
                self.assertEqual(payload["summary"]["time_forfeits"], 0)
                for key in ("raw_score", "corrected_score", "relative_elo", "relative_elo_interval", "externally_calibrated_elo_estimate"):
                    self.assertIn(key, payload["summary"])
                self.assertEqual(payload["summary"]["paired_opening_uncertainty"]["pair_count"], 1)
                self.assertEqual(payload["summary"]["paired_opening_uncertainty"]["unique_opening_pairs"], 1)
                self.assertEqual(payload["summary"]["relative_elo_interval_basis"], "unique_opening_cluster_95_interval_add_half")
                self.assertEqual(payload["schedule"]["repeated_opening_pairs"], 0)
                self.assertEqual(payload["schedule"]["trajectory_count"], 2)
                self.assertIn("OpeningFEN", pgn.read_text(encoding="utf-8"))
        finally:
            match.load_dependencies = old
            if old_chess is None:
                sys.modules.pop("chess", None)
            else:
                sys.modules["chess"] = old_chess

    def test_run_game_book_miss_still_calls_engine(self):
        chess, engine, pgn = fake_runtime(["e2e4"])
        args = match.build_parser().parse_args(["--engine-a", "a", "--engine-b", "b"])
        match.run_game(chess, engine, pgn, Path("a"), Path("b"), 1, True, args)
        self.assertGreater(engine.play_calls, 0)

    def test_run_game_classifies_crash_and_async_timeout(self):
        for error, termination in ((RuntimeError("boom"), "engine crash"), (TimeoutError("timeout"), "time forfeit"), (__import__("asyncio").TimeoutError(), "time forfeit")):
            chess, engine, pgn = fake_runtime(["e2e4"], play_error=error)
            args = match.build_parser().parse_args(["--engine-a", "a", "--engine-b", "b"])
            result = match.run_game(chess, engine, pgn, Path("a"), Path("b"), 1, True, args)
            self.assertEqual(result["termination"], termination)

    def test_default_threads_sends_no_threads_option(self):
        args = match.build_parser().parse_args([
            "--engine-a", "a", "--engine-b", "b",
        ])
        chess, engine, pgn = fake_runtime(["e2e4"])
        result = match.run_game(chess, engine, pgn, Path("a"), Path("b"),
                                1, True, args)
        self.assertFalse(result["crash"])
        # Default threads is 1, so no Threads option should be configured
        for config in engine.configured:
            self.assertNotIn("Threads", config)

    def test_threads_option_sets_both_engines(self):
        args = match.build_parser().parse_args([
            "--engine-a", "a", "--engine-b", "b", "--threads", "4",
        ])
        chess, engine, pgn = fake_runtime(["e2e4"])
        result = match.run_game(chess, engine, pgn, Path("a"), Path("b"),
                                1, True, args)
        self.assertFalse(result["crash"])
        # Both engines should be configured with Threads 4
        self.assertEqual(len(engine.configured), 2)
        for config in engine.configured:
            self.assertEqual(config["Threads"], 4)

    def test_per_engine_threads_override_applies_only_to_that_engine(self):
        args = match.build_parser().parse_args([
            "--engine-a", "a", "--engine-b", "b", "--threads", "2",
            "--engine-a-threads", "8",
        ])
        chess, engine, pgn = fake_runtime(["e2e4"])
        result = match.run_game(chess, engine, pgn, Path("a"), Path("b"),
                                1, True, args)
        self.assertFalse(result["crash"])
        # Engine A (white) should have Threads 8, engine B (black) should have Threads 2
        self.assertEqual(len(engine.configured), 2)
        self.assertEqual(engine.configured[0]["Threads"], 8)   # engine_a (white)
        self.assertEqual(engine.configured[1]["Threads"], 2)   # engine_b (black)

    def test_engine_options_apply_only_to_their_engine(self):
        args = match.build_parser().parse_args([
            "--engine-a", "a", "--engine-b", "b",
            "--engine-b-option", "UCI_LimitStrength=true",
            "--engine-b-option", "UCI_Elo=2000",
        ])
        chess, engine, pgn = fake_runtime(["e2e4"])
        result = match.run_game(chess, engine, pgn, Path("a"), Path("b"),
                                1, True, args)
        self.assertFalse(result["crash"])
        # Engine A (white) has no options, so only engine B is configured.
        self.assertEqual(engine.configured,
                         [{"UCI_LimitStrength": "true", "UCI_Elo": "2000"}])

    def test_engine_option_requires_name_and_value(self):
        for bad in ("UCI_Elo", "=2000"):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                match.build_parser().parse_args([
                    "--engine-a", "a", "--engine-b", "b", "--engine-a-option", bad])

    def test_per_engine_threads_override_on_black_engine(self):
        args = match.build_parser().parse_args([
            "--engine-a", "a", "--engine-b", "b", "--threads", "2",
            "--engine-b-threads", "8",
        ])
        chess, engine, pgn = fake_runtime(["e2e4"])
        result = match.run_game(chess, engine, pgn, Path("a"), Path("b"),
                                1, True, args)
        self.assertFalse(result["crash"])
        # Engine A (white) should have Threads 2, engine B (black) should have Threads 8
        self.assertEqual(len(engine.configured), 2)
        self.assertEqual(engine.configured[0]["Threads"], 2)   # engine_a (white)
        self.assertEqual(engine.configured[1]["Threads"], 8)   # engine_b (black)

    def test_json_config_records_thread_values(self):
        old = match.load_dependencies
        runtime = fake_runtime(["e2e4"], outcomes_after=1)
        old_chess = sys.modules.get("chess")
        sys.modules["chess"] = runtime[0]
        match.load_dependencies = lambda: runtime
        try:
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                engine = root / "engine"
                engine.write_text("engine", encoding="utf-8")
                output = root / "match.json"
                pgn = root / "match.pgn"
                args = match.build_parser().parse_args([
                    "--engine-a", str(engine), "--engine-b", str(engine),
                    "--games", "1", "--max-plies", "1",
                    "--threads", "4",
                    "--engine-a-threads", "2",
                    "--output", str(output), "--pgn", str(pgn),
                ])
                match.run_match(args)
                payload = json.loads(output.read_text(encoding="utf-8"))
                # Check that thread values are in config
                self.assertEqual(payload["config"]["threads"], 4)
                self.assertEqual(payload["config"]["engine_a_threads"], 2)
                self.assertEqual(payload["config"]["engine_b_threads"], 4)
                # Check that thread values are in resource_limits
                self.assertEqual(payload["config"]["resource_limits"]["threads"], 4)
                self.assertEqual(payload["config"]["resource_limits"]["engine_a_threads"], 2)
                self.assertEqual(payload["config"]["resource_limits"]["engine_b_threads"], 4)
        finally:
            match.load_dependencies = old
            if old_chess is None:
                sys.modules.pop("chess", None)
            else:
                sys.modules["chess"] = old_chess

    def _nnue_runtime(self, info_for_ply=None):
        chess, engine, pgn = fake_runtime(["e2e4"], outcomes_after=4)
        original = engine.SimpleEngine.popen_uci

        def popen_uci(path, timeout):
            value = original(path, timeout)
            value.protocol = object()
            plain = value.play
            def play(board, limit, info=None):
                result = plain(board, limit)
                result.info = (info_for_ply or (lambda ply: {}))(len(board.move_stack))
                return result
            value.play = play
            return value
        engine.SimpleEngine.popen_uci = staticmethod(popen_uci)
        return chess, engine, pgn

    def _run_nnue(self, runtime, post_status):
        from unittest import mock
        args = match.build_parser().parse_args(
            ["--engine-a", "a", "--engine-b", "b", "--engine-a-nnue-file", "net"])
        def activation(engine, network, timeout):
            return {"status": "confirmed", "evaluator": "nnue" if network else "classical"}
        with mock.patch.object(match, "_activation", side_effect=activation), \
             mock.patch.object(match, "verify_no_runtime_fallback", side_effect=post_status):
            return match.run_game(*runtime[:1], runtime[1], runtime[2], Path("a"), Path("b"), 1, True, args)

    def test_fallback_info_string_mid_game_rejects_game_with_record(self):
        runtime = self._nnue_runtime(lambda ply: {
            "string": "evaluator_status backend classical_fallback fallback_evals 1"} if ply == 2 else {})
        result = self._run_nnue(runtime, lambda engine, timeout: {"backend": "nnue"})
        self.assertTrue(result["evaluator_fallback"])
        self.assertEqual(result["evaluator_fallback_engines"], ["engine_a"])
        self.assertEqual(result["termination"], "evaluator fallback")
        self.assertFalse(result["crash"])
        self.assertEqual(result["result"], "0-1")
        self.assertTrue(result["evaluator_fallback_errors"])

    def test_post_run_reverification_disqualifies_otherwise_finished_game(self):
        from training.uci_activation import EvaluatorFallbackError
        def failing(engine, timeout):
            raise EvaluatorFallbackError("fallback_evals 4")
        result = self._run_nnue(self._nnue_runtime(), failing)
        self.assertTrue(result["evaluator_fallback"])
        self.assertEqual(result["evaluator_fallback_engines"], ["engine_a"])
        self.assertIn("evaluator fallback", result["termination"])

    def test_healthy_nnue_game_passes_and_classical_engine_is_not_checked(self):
        calls = []
        def healthy(engine, timeout):
            calls.append(engine); return {"backend": "nnue"}
        result = self._run_nnue(self._nnue_runtime(), healthy)
        self.assertFalse(result["evaluator_fallback"])
        self.assertEqual(result["evaluator_fallback_engines"], [])
        self.assertEqual(len(calls), 1)  # only the NNUE-configured engine

    def test_real_python_chess_replays_non_start_pgn_when_available(self):
        try:
            import chess
            import chess.pgn
        except ModuleNotFoundError:
            self.skipTest("python-chess unavailable; real PGN replay is not run")
        class Engine:
            def __init__(self, move): self.move = move
            def play(self, board, limit): return types.SimpleNamespace(move=self.move)
            def quit(self): pass
        engine_module = types.SimpleNamespace(
            Limit=lambda **kwargs: chess.engine.Limit(**kwargs),
            SimpleEngine=types.SimpleNamespace(
                popen_uci=lambda path, timeout: Engine(chess.Move.from_uci("e2e4"))))
        args = match.build_parser().parse_args(["--engine-a", "a", "--engine-b", "b", "--max-plies", "1"])
        result = match.run_game(chess, engine_module, chess.pgn, Path("a"), Path("b"), 1, True, args,
                                "8/8/8/8/8/8/4P3/4K2k w - - 0 1")
        game = chess.pgn.read_game(__import__("io").StringIO(result["pgn"]))
        self.assertEqual(game.board().fen(), "8/8/8/8/8/8/4P3/4K2k w - - 0 1")
        self.assertEqual(len(list(game.mainline_moves())), 1)


class SprtTest(unittest.TestCase):
    def test_trinomial_llr_matches_hand_computed_values(self):
        # Mean 0.5 exactly, so p0 = pdf and only the H1 reweighting remains:
        # s1 = logistic(5 Elo) = 0.507194; LLR ~ N (s1-s0)(2m-s0-s1)/(2 var).
        llr = match.sprt_llr([300, 400, 300], 0, 5)
        self.assertAlmostEqual(llr, -0.17257, places=4)
        self.assertEqual(match.sprt_llr([0, 0, 0], 0, 5), 0.0)

    def test_pentanomial_llr_sign_magnitude_and_scaling(self):
        def normal_approximation(counts, elo0, elo1):
            n = sum(counts)
            scores = [i / (len(counts) - 1) for i in range(len(counts))]
            mean = sum(c * v for c, v in zip(counts, scores)) / n
            var = sum(c * (v - mean) ** 2 for c, v in zip(counts, scores)) / n
            s0, s1 = match.logistic_score(elo0), match.logistic_score(elo1)
            return n * (s1 - s0) * (2 * mean - s0 - s1) / (2 * var)

        # fishtest-style [LL, LD, DD/WL, WD, WW] pair counts, [0, 5] bounds.
        strong = [5, 80, 300, 90, 25]
        weak = [25, 90, 300, 80, 5]
        self.assertAlmostEqual(match.sprt_llr(strong, 0, 5), 2.2119, places=3)
        self.assertGreater(match.sprt_llr(strong, 0, 5), 0)
        self.assertLess(match.sprt_llr(weak, 0, 5), 0)
        for counts, bounds in ((strong, (0, 5)), (weak, (0, 5)), ([40, 150, 500, 100, 30], (0, 10))):
            exact = match.sprt_llr(counts, *bounds)
            self.assertAlmostEqual(exact, normal_approximation(counts, *bounds),
                                   delta=0.05 * abs(exact) + 0.01)
        self.assertAlmostEqual(match.sprt_llr([40, 150, 500, 100, 30], 0, 10), -8.0605, places=3)
        # The LLR is linear in sample size for a fixed distribution.
        self.assertAlmostEqual(match.sprt_llr([10 * c for c in strong], 0, 5),
                               10 * match.sprt_llr(strong, 0, 5), places=6)

    def test_decision_bounds_and_defaults(self):
        lower, upper, outcome = match.sprt_decision(0.0, 0.05, 0.05)
        self.assertAlmostEqual(lower, -2.944439, places=5)
        self.assertAlmostEqual(upper, 2.944439, places=5)
        self.assertEqual(outcome, "inconclusive")
        self.assertEqual(match.sprt_decision(2.95, 0.05, 0.05)[2], "H1")
        self.assertEqual(match.sprt_decision(-2.95, 0.05, 0.05)[2], "H0")
        lower, upper, _ = match.sprt_decision(0.0, 0.1, 0.2)
        self.assertAlmostEqual(lower, math.log(0.2 / 0.9))
        self.assertAlmostEqual(upper, math.log(0.8 / 0.1))

    def test_argument_validation(self):
        parse = match.build_parser().parse_args
        base = ["--engine-a", "a", "--engine-b", "b"]
        self.assertEqual(parse(base + ["--sprt", "0,5"]).sprt, (0.0, 5.0))
        self.assertEqual(parse(base + ["--sprt=-2.5,2.5"]).sprt, (-2.5, 2.5))
        self.assertIsNone(parse(base).sprt)
        self.assertEqual((parse(base).sprt_alpha, parse(base).sprt_beta), (0.05, 0.05))
        for bad in ("5", "0,5,10", "a,b", "", "5,0", "3,3", "0,nan", "0,inf"):
            with self.subTest(bad=bad), contextlib.redirect_stderr(io.StringIO()), \
                    self.assertRaises(SystemExit):
                parse(base + ["--sprt=" + bad])
        for flag in ("--sprt-alpha", "--sprt-beta"):
            for bad in ("0", "1", "-0.1", "x"):
                with self.subTest(flag=flag, bad=bad), contextlib.redirect_stderr(io.StringIO()), \
                        self.assertRaises(SystemExit):
                    parse(base + ["--sprt", "0,5", f"{flag}={bad}"])

    def run_scripted(self, extra, outcomes, games):
        """Run run_match on the fake engine, forcing each game's result.

        ``outcomes`` takes the 0-based game index and returns "A", "B" or "D"
        (win for engine A, win for engine B, or a draw).
        """
        runtime = fake_runtime(["e2e4", "e7e5"], outcomes_after=2)
        real_run_game = match.run_game
        played = []

        def scripted(*args, **kwargs):
            game = real_run_game(*args, **kwargs)
            kind = outcomes(len(played))
            a_white = game["white"] == "engine-a"
            game["result"] = {"D": "1/2-1/2", "A": "1-0" if a_white else "0-1",
                              "B": "0-1" if a_white else "1-0"}[kind]
            played.append(kind)
            return game

        old_deps, old_run_game, old_chess = (match.load_dependencies, match.run_game,
                                             sys.modules.get("chess"))
        sys.modules["chess"] = runtime[0]
        match.load_dependencies = lambda: runtime
        match.run_game = scripted
        try:
            with tempfile.TemporaryDirectory() as directory:
                opening = Path(directory) / "openings.epd"
                opening.write_text("startpos; id a;\n", encoding="utf-8")
                output, pgn = Path(directory) / "r.json", Path(directory) / "r.pgn"
                argv = ["--engine-a", __file__, "--engine-b", __file__, "--games", str(games),
                        "--output", str(output), "--pgn", str(pgn)] + extra
                if "--paired-openings" in extra:
                    argv += ["--openings", str(opening)]
                with contextlib.redirect_stdout(io.StringIO()):
                    match.run_match(match.build_parser().parse_args(argv))
                payload = json.loads(output.read_text(encoding="utf-8"))
                self.assertTrue(pgn.read_text(encoding="utf-8"))
        finally:
            match.load_dependencies, match.run_game = old_deps, old_run_game
            if old_chess is None:
                sys.modules.pop("chess", None)
            else:
                sys.modules["chess"] = old_chess
        return payload, played

    def test_trinomial_stops_early_on_h1(self):
        payload, played = self.run_scripted(["--sprt", "0,5"], lambda i: "A", 1000)
        sprt = payload["summary"]["sprt"]
        self.assertEqual(sprt["outcome"], "H1")
        self.assertEqual(sprt["model"], "trinomial")
        self.assertGreaterEqual(sprt["llr"], sprt["upper_bound"])
        self.assertLess(len(played), 1000)
        self.assertEqual(sprt["games_used"], len(played))
        self.assertIsNone(sprt["pairs_used"])
        self.assertEqual(len(payload["games"]), len(played))
        self.assertEqual(payload["summary"]["engine_a_wins"], len(played))
        self.assertEqual(payload["config"]["sprt"],
                         {"elo0": 0.0, "elo1": 5.0, "alpha": 0.05, "beta": 0.05})
        # Stopped the moment the bound was crossed, not one game later.
        before = match.sprt_llr(match.sprt_counts(payload["games"][:-1], False), 0, 5)
        self.assertLess(before, sprt["upper_bound"])

    def test_trinomial_stops_early_on_h0(self):
        payload, played = self.run_scripted(["--sprt", "0,5"], lambda i: "B", 1000)
        sprt = payload["summary"]["sprt"]
        self.assertEqual(sprt["outcome"], "H0")
        self.assertLessEqual(sprt["llr"], sprt["lower_bound"])
        self.assertLess(len(played), 1000)

    def test_pentanomial_stops_on_whole_pairs_in_both_directions(self):
        for kind, expected in (("A", "H1"), ("B", "H0")):
            payload, played = self.run_scripted(
                ["--sprt", "0,10", "--paired-openings", "--sprt-alpha", "0.1", "--sprt-beta", "0.1"],
                lambda i, kind=kind: kind, 400)
            sprt = payload["summary"]["sprt"]
            self.assertEqual(sprt["outcome"], expected)
            self.assertEqual(sprt["model"], "pentanomial")
            self.assertEqual(len(played) % 2, 0)
            self.assertEqual(sprt["pairs_used"], len(played) // 2)
            self.assertEqual(sprt["games_used"], len(played))
            self.assertLess(len(played), 400)
            self.assertEqual(sum(sprt["counts"]), sprt["pairs_used"])
            self.assertEqual(payload["summary"]["paired_opening_uncertainty"]["pair_count"],
                             sprt["pairs_used"])
            self.assertEqual(payload["schedule"]["trajectory_count"], len(played))

    def test_cap_gives_inconclusive(self):
        payload, played = self.run_scripted(["--sprt", "0,5"], lambda i: "D", 6)
        sprt = payload["summary"]["sprt"]
        self.assertEqual(len(played), 6)
        self.assertEqual(sprt["outcome"], "inconclusive")
        self.assertEqual(sprt["games_used"], 6)
        self.assertEqual(sprt["counts"], [0, 6, 0])
        self.assertTrue(sprt["lower_bound"] < sprt["llr"] < sprt["upper_bound"])

    def test_paired_cap_gives_inconclusive(self):
        payload, played = self.run_scripted(
            ["--sprt", "0,5", "--paired-openings"], lambda i: "D", 4)
        sprt = payload["summary"]["sprt"]
        self.assertEqual((sprt["outcome"], sprt["pairs_used"], sprt["counts"]),
                         ("inconclusive", 2, [0, 0, 2, 0, 0]))

    def test_summary_has_no_sprt_without_flag(self):
        payload, played = self.run_scripted([], lambda i: "A", 4)
        self.assertEqual(len(played), 4)
        self.assertNotIn("sprt", payload["summary"])
        self.assertNotIn("sprt", payload["config"])


class ConcurrencyTest(unittest.TestCase):
    def run_indexed(self, extra, outcome, games, concurrency):
        """Run run_match with results fixed by game number, not completion order.

        Each game sleeps by its index so later games often finish first.
        Returns the payload and the (game number, white_is_a, opening) calls.
        """
        runtime = fake_runtime(["e2e4", "e7e5"], outcomes_after=2)
        real_run_game = match.run_game
        calls, lock = [], threading.Lock()

        def scripted(chess, engine_module, pgn_module, engine_a, engine_b, number,
                     white_is_a, args, opening_fen=None, registry=None):
            time.sleep(0.001 * ((number * 7) % 5))
            game = real_run_game(chess, engine_module, pgn_module, engine_a, engine_b, number,
                                 white_is_a, args, opening_fen, registry=registry)
            a_white = game["white"] == "engine-a"
            game["result"] = {"D": "1/2-1/2", "A": "1-0" if a_white else "0-1",
                              "B": "0-1" if a_white else "1-0"}[outcome(number - 1)]
            with lock:
                calls.append((number, white_is_a, opening_fen))
            return game

        old_deps, old_run_game, old_chess = (match.load_dependencies, match.run_game,
                                             sys.modules.get("chess"))
        sys.modules["chess"] = runtime[0]
        match.load_dependencies = lambda: runtime
        match.run_game = scripted
        try:
            with tempfile.TemporaryDirectory() as directory:
                opening = Path(directory) / "openings.epd"
                opening.write_text("o1; id a;\no2; id b;\no3; id c;\n", encoding="utf-8")
                output, pgn = Path(directory) / "r.json", Path(directory) / "r.pgn"
                argv = ["--engine-a", __file__, "--engine-b", __file__, "--games", str(games),
                        "--seed", "5", "--openings", str(opening), "--output", str(output),
                        "--pgn", str(pgn), "--concurrency", str(concurrency)] + extra
                with contextlib.redirect_stdout(io.StringIO()):
                    match.run_match(match.build_parser().parse_args(argv))
                payload = json.loads(output.read_text(encoding="utf-8"))
                payload["pgn_text"] = pgn.read_text(encoding="utf-8")
        finally:
            match.load_dependencies, match.run_game = old_deps, old_run_game
            if old_chess is None:
                sys.modules.pop("chess", None)
            else:
                sys.modules["chess"] = old_chess
        return payload, calls

    def assert_same_match(self, sequential, concurrent, concurrency):
        for key in ("games", "summary", "schedule", "pgn_text"):
            self.assertEqual(sequential[key], concurrent[key], key)
        self.assertNotIn("concurrency", sequential["config"])
        self.assertEqual(concurrent["config"].pop("concurrency"), concurrency)
        for config in (sequential["config"], concurrent["config"]):
            # Each run has its own temporary openings path.
            self.assertTrue(config.pop("openings").endswith("openings.epd"))
        self.assertEqual(sequential["config"], concurrent["config"])

    def test_concurrent_games_keep_sequential_assignments_and_results(self):
        outcome = lambda i: "ADBDA"[i % 5]
        for extra in ([], ["--paired-openings"]):
            with self.subTest(extra=extra):
                sequential, sequential_calls = self.run_indexed(extra, outcome, 12, 1)
                concurrent, concurrent_calls = self.run_indexed(extra, outcome, 12, 3)
                self.assertEqual(sequential_calls, sorted(sequential_calls))
                self.assertEqual(sorted(concurrent_calls), sequential_calls)
                self.assertEqual([game["game"] for game in concurrent["games"]],
                                 list(range(1, 13)))
                self.assert_same_match(sequential, concurrent, 3)

    def test_sprt_stops_on_the_game_ordered_prefix(self):
        # Engine A wins except every third game, a draw; the stop point is
        # reached mid-batch, so later games are in flight or already done.
        outcome = lambda i: "D" if i % 3 == 2 else "A"
        for extra in (["--sprt", "0,20"], ["--sprt", "0,20", "--paired-openings"]):
            with self.subTest(extra=extra):
                sequential, _ = self.run_indexed(extra, outcome, 400, 1)
                concurrent, calls = self.run_indexed(extra, outcome, 400, 4)
                used = sequential["summary"]["sprt"]["games_used"]
                self.assertEqual(sequential["summary"]["sprt"]["outcome"], "H1")
                self.assertLess(used, 400)
                self.assertEqual(concurrent["summary"]["sprt"]["games_used"], used)
                self.assertEqual(len(concurrent["games"]), used)
                # Speculative games past the prefix may run but are discarded.
                self.assertGreaterEqual(len(calls), used)
                self.assertLessEqual(len(calls), used + 4)
                self.assert_same_match(sequential, concurrent, 4)

    def test_stop_kills_in_flight_games_and_discards_their_results(self):
        class Engine:
            def __init__(self):
                self.closed = threading.Event()
            def close(self):
                self.closed.set()

        engines, lock = [], threading.Lock()

        def play(index, opening_fen, white_is_a, registry):
            if index == 0:
                return {"game": 1}
            engine = Engine()
            with lock:
                engines.append(engine)
            registry.add(engine)
            if not engine.closed.wait(10):
                raise AssertionError("in-flight game was not killed")
            return {"game": index + 1, "killed": True}

        started = time.monotonic()
        games = match.play_schedule([(None, True)] * 10, play, 3, lambda games: True)
        self.assertLess(time.monotonic() - started, 5)
        self.assertEqual(games, [{"game": 1}])
        self.assertLessEqual(len(engines), 2)  # nothing past the first batch started
        self.assertTrue(all(engine.closed.is_set() for engine in engines))

    def test_cancelled_registry_refuses_and_kills_new_engines(self):
        registry = match.EngineRegistry()
        registry.kill_all()
        closed = []
        engine = types.SimpleNamespace(close=lambda: closed.append(True))
        with self.assertRaises(match.GameCancelled):
            registry.add(engine)
        self.assertEqual(closed, [True])

    def test_game_error_propagates_after_killing_other_games(self):
        killed = threading.Event()

        def play(index, opening_fen, white_is_a, registry):
            if index == 1:
                raise RuntimeError("harness failure")
            registry.add(types.SimpleNamespace(close=killed.set))
            killed.wait(10)
            return {}

        with self.assertRaisesRegex(RuntimeError, "harness failure"):
            match.play_schedule([(None, True)] * 4, play, 2, lambda games: False)
        self.assertTrue(killed.is_set())

    def test_interrupt_kills_real_engine_processes(self):
        try:
            import chess
            import chess.engine
        except ModuleNotFoundError:
            self.skipTest("python-chess is not installed")
        script = ("import sys\n"
                  "for line in sys.stdin:\n"
                  "    command = line.strip()\n"
                  "    if command == 'uci': print('id name hang\\nuciok', flush=True)\n"
                  "    elif command == 'isready': print('readyok', flush=True)\n"
                  "    elif command == 'quit': break\n")  # never answers "go"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "hang_engine.py"
            path.write_text(script, encoding="utf-8")
            pids, lock, ready = [], threading.Lock(), threading.Event()

            def play(index, opening_fen, white_is_a, registry):
                if index == 0:
                    ready.wait(10)
                    return {}
                engine = chess.engine.SimpleEngine.popen_uci([sys.executable, str(path)], timeout=10)
                registry.add(engine)
                with lock:
                    pids.append(engine.transport.get_pid())
                    if len(pids) == 2:
                        ready.set()
                try:
                    engine.play(chess.Board(), chess.engine.Limit(time=0.01))
                except Exception:
                    pass
                return {}

            def interrupt(games):
                raise KeyboardInterrupt

            with self.assertRaises(KeyboardInterrupt):
                match.play_schedule([(None, True)] * 3, play, 3, interrupt)
            self.assertEqual(len(pids), 2)
            deadline = time.monotonic() + 5
            alive = list(pids)
            while alive and time.monotonic() < deadline:
                alive = [pid for pid in alive if _process_alive(pid)]
                time.sleep(0.02)
            self.assertEqual(alive, [], "engine processes outlived the interrupted match")

    def test_concurrency_flag_defaults_to_one_and_must_be_positive(self):
        parse = match.build_parser().parse_args
        base = ["--engine-a", "a", "--engine-b", "b"]
        self.assertEqual(parse(base).concurrency, 1)
        self.assertEqual(parse(base + ["--concurrency", "4"]).concurrency, 4)
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            parse(base + ["--concurrency", "0"])


def _process_alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def fake_runtime(moves, initial_fen="startpos", play_error=None, outcomes_after=None,
                 engine_options=()):
    class Board:
        def __init__(self, fen=None):
            self._fen = fen or "startpos"; self.turn = True; self.move_stack = []
            chess.boards.append(self)
        def is_valid(self): return True
        def fen(self): return self._fen
        @property
        def legal_moves(self): return [moves[min(len(self.move_stack), len(moves) - 1)]] if moves[0] != "illegal" else []
        def outcome(self, claim_draw=True):
            return types.SimpleNamespace(result=lambda: "1/2-1/2", termination=types.SimpleNamespace(name="DRAW")) if outcomes_after and len(self.move_stack) >= outcomes_after else None
        def push(self, move): self.move_stack.append(move); self.turn = not self.turn
    class Engine:
        def __init__(self): self.configured = []
        id = {"name": "chess-engine"}
        options = frozenset(engine_options)
        def configure(self, options): self.configured.append(options); engine.configured.append(options)
        def play(self, board, limit):
            engine.play_calls += 1
            if play_error: raise play_error
            return types.SimpleNamespace(move=moves[min(len(board.move_stack), len(moves) - 1)])
        def quit(self): pass
    class SimpleEngine:
        instances = []
        @staticmethod
        def popen_uci(path, timeout):
            value = Engine(); SimpleEngine.instances.append(value); return value
    class Game:
        def __init__(self): self.headers = {}
        def add_variation(self, move): return self
        def accept(self, exporter): return exporter.render(self)
    class Exporter:
        def __init__(self, **kwargs): pass
        def render(self, game): return "\n".join(f'[{k} "{v}"]' for k, v in game.headers.items())
    chess = types.SimpleNamespace(WHITE=True, BLACK=False, boards=[] , Board=Board)
    engine = types.SimpleNamespace(Limit=lambda **kwargs: kwargs, SimpleEngine=SimpleEngine, configured=[], play_calls=0)
    pgn = types.SimpleNamespace(Game=Game, StringExporter=Exporter)
    return chess, engine, pgn


if __name__ == "__main__":
    unittest.main()
