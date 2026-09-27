import hashlib
import importlib.util
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path

from training.nnue.format import FEATURE_COUNT, encode_weight_file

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
        result = match.run_game(chess, engine, pgn, Path("a"), Path("b"),
                                1, False, args)
        self.assertFalse(result["crash"])
        self.assertEqual(engine.configured, [
            {"NNUEFile": str(Path("candidate.nnue").resolve())},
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

    def test_openings_ignore_comments_and_validate_in_order(self):
        fake = types.SimpleNamespace(Board=lambda fen: None)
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
        values = {
            "white_bias": [0.0],
            "black_bias": [0.0],
            "white_transformer": [0.0] * FEATURE_COUNT,
            "black_transformer": [0.0] * FEATURE_COUNT,
            "linear1": [0.0, 0.0],
            "linear1_bias": [0.0],
            "linear2": [0.0],
            "linear2_bias": [0.0],
            "output": [0.0],
            "output_bias": 0.0,
        }
        binary, header = encode_weight_file(
            values,
            feature_count=FEATURE_COUNT,
            accumulator_size=1,
            hidden_size=1,
            transformer_scale=0.25,
            dense_scale=0.25,
            output_scale=100.0,
        )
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
                network.write_bytes(binary)
                manifest = root / "candidate.manifest.json"
                training_config = {"seed": 0, "epochs": 1}
                manifest_payload = {
                    "manifest_version": 1,
                    "kind": "nnue-candidate",
                    "format": {
                        "magic": "CHNNUE01",
                        "version": header.version,
                        "header_size": header.header_size,
                    },
                    "feature_layout_id": header.feature_layout_id,
                    "architecture": {
                        "feature_count": header.feature_count,
                        "accumulator_size": header.accumulator_size,
                        "hidden_size": header.hidden_size,
                    },
                    "quantization_scales": {
                        "transformer": header.transformer_scale,
                        "dense": header.dense_scale,
                    },
                    "output_scale": header.output_scale,
                    "score_contract": {
                        "model_output_units": "normalized_evaluator_units",
                        "perspective": "side_to_move",
                        "output_scale": header.output_scale,
                    },
                    "checkpoint": {"sha256": "b" * 64},
                    "training": {
                        "config": training_config,
                        "config_sha256": hashlib.sha256(
                            json.dumps(
                                training_config,
                                sort_keys=True,
                                separators=(",", ":"),
                            ).encode("utf-8")
                        ).hexdigest(),
                        "dataset_manifest_sha256": "a" * 64,
                    },
                    "network": {
                        "path": str(network),
                        "sha256": hashlib.sha256(binary).hexdigest(),
                        "payload_crc32": header.payload_crc32,
                        "payload_size": header.payload_size,
                    },
                }
                manifest.write_text(json.dumps(manifest_payload), encoding="utf-8")
                output = root / "match.json"
                pgn = root / "match.pgn"
                args = match.build_parser().parse_args([
                    "--engine-a", str(engine), "--engine-b", str(engine),
                    "--games", "2", "--max-plies", "2",
                    "--nnue-file", str(network), "--nnue-manifest", str(manifest),
                    "--output", str(output), "--pgn", str(pgn),
                ])
                match.run_match(args)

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
        self.assertEqual(chess.boards[0].fen, "custom-fen")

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
                with self.assertRaisesRegex(SystemExit, r"cannot read openings: .*invalid FEN on line 1"):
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
                opening.write_text("fen-a; id a;\nfen-b; id b;\n", encoding="utf-8")
                output, pgn = Path(directory) / "result.json", Path(directory) / "result.pgn"
                args = match.build_parser().parse_args(["--engine-a", __file__, "--engine-b", __file__, "--games", "2", "--seed", "7", "--openings", str(opening), "--paired-openings", "--output", str(output), "--pgn", str(pgn), "--own-book", "true", "--book-file", "book", "--opponent-elo", "1500"])
                match.run_match(args)
                payload = json.loads(output.read_text(encoding="utf-8"))
                self.assertEqual(payload["config"]["engine_a"], __file__)
                self.assertEqual(payload["config"]["engine_b"], __file__)
                self.assertEqual(payload["config"]["depth"], 3)
                self.assertEqual(payload["config"]["openings"], str(opening))
                self.assertTrue(payload["config"]["paired_openings"])
                self.assertEqual(payload["config"]["seed"], 7)
                self.assertEqual(payload["config"]["own_book"], "true")
                self.assertEqual(payload["config"]["book_file"], "book")
                self.assertEqual(payload["config"]["evaluator"]["name"], "classical")
                self.assertEqual(payload["config"]["evaluator"]["nnue"], "unimplemented")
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
                for key in ("raw_score", "corrected_score", "relative_elo", "relative_elo_interval", "absolute_elo_estimate"):
                    self.assertIn(key, payload["summary"])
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


def fake_runtime(moves, initial_fen="startpos", play_error=None, outcomes_after=None):
    class Board:
        def __init__(self, fen=None):
            self.fen = fen or "startpos"; self.turn = True; self.move_stack = []
            chess.boards.append(self)
        @property
        def legal_moves(self): return [moves[min(len(self.move_stack), len(moves) - 1)]] if moves[0] != "illegal" else []
        def outcome(self, claim_draw=True):
            return types.SimpleNamespace(result=lambda: "1/2-1/2", termination=types.SimpleNamespace(name="DRAW")) if outcomes_after and len(self.move_stack) >= outcomes_after else None
        def push(self, move): self.move_stack.append(move); self.turn = not self.turn
    class Engine:
        def __init__(self): self.configured = []
        id = {"name": "chess-engine"}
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
