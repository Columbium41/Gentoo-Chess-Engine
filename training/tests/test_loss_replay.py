import io
import json
import tempfile
import unittest
from pathlib import Path

import chess
import chess.engine
import chess.pgn

from training.nnue import loss_replay as lr


def _pgn(white: str, black: str, moves: str, result: str, fen: str | None = None) -> str:
    headers = [f'[White "{white}"]', f'[Black "{black}"]', f'[Result "{result}"]']
    if fen:
        headers += ['[SetUp "1"]', f'[FEN "{fen}"]']
    return "\n".join(headers) + f"\n\n{moves} {result}\n\n"


class ReplayTest(unittest.TestCase):
    def test_replay_rejects_illegal_and_false_mate(self):
        game = chess.pgn.read_game(io.StringIO(_pgn("engine-a", "engine-b", "1. e4 e5", "*")))
        record = lr.replay_game(game)
        self.assertEqual(record["moves"], ["e2e4", "e7e5"])
        self.assertEqual(record["game_sha256"], lr.game_identity(chess.STARTING_FEN, ["e2e4", "e7e5"]))
        bad = chess.pgn.read_game(io.StringIO(_pgn("engine-a", "engine-b", "1. e4 e4", "*")))
        with self.assertRaises(ValueError):
            lr.replay_game(bad)
        game.headers["Termination"] = "checkmate"
        with self.assertRaises(ValueError):
            lr.replay_game(game)

    def test_load_gate_games_dedupes_and_hashes_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            prefix = Path(tmp) / "x.gate"
            same = _pgn("engine-a", "engine-b", "1. f3 e5 2. g4 Qh4#", "0-1")
            other = _pgn("engine-b", "engine-a", "1. e4 e5", "*")
            for slot in lr.SLOTS:
                Path(f"{prefix}-{slot}.pgn").write_text(same + (other if slot.startswith("long") else ""))
            json.dump({"config": {"activation_by_game": [
                {"engine_a": {"evaluator": "nnue"}, "engine_b": {"evaluator": "classical"}}]}},
                Path(f"{prefix}-short-champion.json").open("w"))
            sources, games = lr.load_gate_games(prefix)
            self.assertEqual(len(sources), 4)
            self.assertEqual(sources[0]["pgn_sha256"], lr.sha256_file(Path(f"{prefix}-short-champion.pgn")))
            self.assertEqual(len(games), 2)
            self.assertEqual(games[0]["game_id"], "g01")
            self.assertEqual(len(games[0]["occurrences"]), 4)
            self.assertEqual(games[0]["modes"], ["short", "long"])
            self.assertEqual(games[1]["nnue_color"], "black")

    def test_load_gate_games_rejects_non_candidate_engine_a(self):
        with tempfile.TemporaryDirectory() as tmp:
            prefix = Path(tmp) / "x.gate"
            for slot in lr.SLOTS:
                Path(f"{prefix}-{slot}.pgn").write_text(_pgn("engine-a", "engine-b", "1. e4", "*"))
            json.dump({"config": {"activation_by_game": [
                {"engine_a": {"evaluator": "classical"}, "engine_b": {"evaluator": "classical"}}]}},
                Path(f"{prefix}-long-classical.json").open("w"))
            with self.assertRaises(ValueError):
                lr.load_gate_games(prefix)


class FirstErrorTest(unittest.TestCase):
    # Black hangs the queen with 2...Qh4 and White captures it.
    GAME = {"start_fen": chess.STARTING_FEN, "nnue_color": "black",
            "moves": ["e2e4", "e7e5", "g1f3", "d8h4", "f3h4", "a7a6"]}

    @staticmethod
    def _material_score(board):
        return lr.material_balance(board, board.turn) * 100

    def test_material_loss_is_first_consequential_error(self):
        # Material-only teacher: Qh4 leaves the queen en prise, seen one ply later.
        def score(board):
            best = max((-self._material_score(self._push(board, m)) for m in board.legal_moves),
                       default=0)
            return max(self._material_score(board), best)
        found = lr.find_first_error(self.GAME, score)
        self.assertTrue(found["found"])
        self.assertEqual(found["move"], "d8h4")
        self.assertEqual(found["ply_index"], 3)
        self.assertGreaterEqual(found["loss_cp"], lr.ERROR_THRESHOLD_CP)
        self.assertEqual(found["subtype"]["kind"], "material_loss")
        self.assertEqual(found["subtype"]["material_drop_units"], 9)

    @staticmethod
    def _push(board, move):
        child = board.copy()
        child.push(move)
        return child

    def test_unconfirmed_candidate_error_is_skipped(self):
        scores = iter([0, 0, 0, 500, 0, 0])  # (before, child) per candidate move
        found = lr.find_first_error(self.GAME, lambda board: next(scores),
                                    confirm_fn=lambda board, move: 20)
        self.assertFalse(found["found"])
        self.assertEqual(found["scan"][1]["confirmed_loss_cp"], 20)

    def test_still_winning_and_conversion_thresholds(self):
        self.assertFalse(lr.is_consequential(1200, 600))
        self.assertTrue(lr.is_consequential(400, 100))
        self.assertFalse(lr.is_consequential(100, -40))
        subtype = lr.error_subtype(chess.STARTING_FEN, ["e2e4", "e7e5", "g1f3"], 2, 400, chess.WHITE)
        self.assertEqual(subtype["kind"], "failed_conversion")
        subtype = lr.error_subtype(chess.STARTING_FEN, ["e2e4", "e7e5", "g1f3"], 2, 0, chess.WHITE)
        self.assertEqual(subtype["kind"], "rejected_tactical_choice")

    def test_terminal_scores_do_not_search(self):
        mate = chess.Board("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3")
        self.assertEqual(lr.terminal_or_score(mate, lambda b: 1 / 0), -lr.MATE_CP)


class ClassificationTest(unittest.TestCase):
    RANKING = [{"move": "a", "score_cp": 30}, {"move": "b", "score_cp": -10},
               {"move": "c", "score_cp": -500}]

    def test_teacher_loss(self):
        self.assertEqual(lr.teacher_loss(self.RANKING, "c"), 530)
        self.assertEqual(lr.teacher_loss(self.RANKING, "b"), 40)
        self.assertIsNone(lr.teacher_loss(self.RANKING, "zz"))

    def test_rules(self):
        base = {"mode": "short", "nnue_gate": 500, "classical_gate": 500,
                "nnue_ranking_top": 500, "nnue_deep": 500, "classical_deep": 500}
        self.assertEqual(lr.classify({**base, "classical_gate": 0})["class"], "evaluation")
        self.assertEqual(lr.classify({**base, "nnue_ranking_top": 0})["class"], "search_behavior")
        self.assertEqual(lr.classify({**base, "nnue_deep": 0})["class"], "time_depth")
        self.assertEqual(lr.classify({**base, "classical_deep": 0})["class"], "evaluation")
        self.assertEqual(lr.classify(base)["class"], "unresolved")
        self.assertEqual(lr.classify({**base, "nnue_gate": 0})["class"], "search_behavior")
        self.assertEqual(lr.classify({**base, "mode": "long", "nnue_gate": 0})["class"], "time_depth")
        self.assertEqual(lr.classify({**base, "nnue_gate": None})["class"], "unresolved")

    def test_dominant_failure_counts_and_ties(self):
        result = lr.dominant_failure(["evaluation", "time_depth", "evaluation"])
        self.assertEqual((result["class"], result["count"], result["total"]), ("evaluation", 2, 3))
        self.assertFalse(result["tie"])
        self.assertTrue(lr.dominant_failure(["time_depth", "evaluation"])["tie"])

    def test_static_preference_and_root_pov(self):
        rows = [{"move": "c", "static_root_pov": 40}, {"move": "a", "static_root_pov": 10}]
        pref = lr.static_preference(rows, "a", "c")
        self.assertTrue(pref["prefers_played"])
        self.assertEqual((pref["teacher_best_rank"], pref["played_rank"], pref["static_spread"]), (2, 1, 30))
        board = chess.Board()
        self.assertEqual(lr.root_pov_static({"raw_score": 25}, board, chess.BLACK), -25)
        self.assertEqual(lr.root_pov_static({"status": "terminal", "kind": "mate"}, board, chess.BLACK),
                         lr.MATE_CP)


class SuiteTest(unittest.TestCase):
    def _suite(self):
        case = {"id": "g01-ply4", "start_fen": chess.STARTING_FEN,
                "moves_before": ["e2e4", "e7e5", "g1f3"],
                "fen": lr.board_at(chess.STARTING_FEN, ["e2e4", "e7e5", "g1f3"]).fen()}
        return {"schema_version": lr.SCHEMA_VERSION, "kind": lr.SUITE_KIND,
                "cases": [case], "cases_sha256": lr.canonical_sha256([case])}

    def test_load_suite_verifies_hash_and_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "suite.json"
            lr.write_new_json(path, self._suite())
            self.assertEqual(len(lr.load_suite(path)["cases"]), 1)
            with self.assertRaises(FileExistsError):
                lr.write_new_json(path, {})
            tampered = self._suite()
            tampered["cases"][0]["fen"] = chess.STARTING_FEN
            bad = Path(tmp) / "bad.json"
            lr.write_new_json(bad, tampered)
            with self.assertRaisesRegex(ValueError, "hash"):
                lr.load_suite(bad)
            tampered["cases_sha256"] = lr.canonical_sha256(tampered["cases"])
            worse = Path(tmp) / "worse.json"
            lr.write_new_json(worse, tampered)
            with self.assertRaisesRegex(ValueError, "replayed FEN"):
                lr.load_suite(worse)

    def test_summarize_arm(self):
        rows = [{"teacher_loss_cp": 0, "repeats_played_move": False, "static_prefers_played": False},
                {"teacher_loss_cp": 800, "repeats_played_move": True, "static_prefers_played": True},
                {"teacher_loss_cp": 200, "repeats_played_move": False, "static_prefers_played": None}]
        summary = lr.summarize_arm(rows)
        self.assertEqual((summary["avoided_error"], summary["repeated_played_move"],
                          summary["static_prefers_played_over_teacher_best"],
                          summary["static_comparisons"], summary["median_teacher_loss_cp"]),
                         (1, 1, 1, 2, 200))


class LegacyActivationTest(unittest.TestCase):
    def test_legacy_binary_activation_requires_matching_evaluator_line(self):
        import sys
        with tempfile.TemporaryDirectory() as tmp:
            network = Path(tmp) / "net.nnue"
            network.write_bytes(b"x")
            fake = Path(tmp) / "engine.py"
            fake.write_text(
                "import sys\n"
                "net = None\n"
                "for line in sys.stdin:\n"
                "    line = line.strip()\n"
                "    if line == 'uci': print('id name fake\\noption name NNUEFile type string default <empty>\\n'\n"
                "                           'option name Hash type spin default 16 min 1 max 64\\n'\n"
                "                           'option name Threads type spin default 1 min 1 max 1\\nuciok', flush=True)\n"
                "    elif line.startswith('setoption name NNUEFile value '): net = line.split(' value ', 1)[1]\n"
                "    elif line == 'isready':\n"
                "        print('info string evaluator ' + ('nnue file ' + net if net else 'classical'))\n"
                "        print('readyok', flush=True)\n"
                "    elif line == 'quit': break\n")
            fake.chmod(0o755)
            launcher = Path(tmp) / "engine.sh"
            launcher.write_text(f"#!/bin/sh\nexec {sys.executable} {fake}\n")
            launcher.chmod(0o755)
            engine = chess.engine.SimpleEngine.popen_uci(str(launcher))
            try:
                engine.configure({"NNUEFile": str(network.resolve())})
                record = lr.legacy_activation(engine, network, 5.0, "no evaluator_status")
                self.assertEqual(record["evaluator"], "nnue")
                self.assertEqual(record["network_sha256"], lr.sha256_file(network))
                self.assertIn("unavailable", record["fallback_visibility"])
                with self.assertRaises(RuntimeError):
                    lr.legacy_activation(engine, None, 5.0, "x")
            finally:
                engine.quit()


if __name__ == "__main__":
    unittest.main()
