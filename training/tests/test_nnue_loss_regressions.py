import hashlib
import io
import json
import unittest
from pathlib import Path

import chess
import chess.pgn

from training.nnue.diagnostics import load_diagnostics


ROOT = Path(__file__).parents[2]


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def replay_provenance(game, record):
    """Check the source game and every FEN/chain digest through queen capture."""
    headers = record["source_headers"]
    for name in ("Round", "White", "Black", "Result", "FEN"):
        assert game.headers.get(name) == headers[name], f"source header mismatch: {name}"
    assert game.headers["Round"] == str(record["source_game_round"])
    candidate_color = "white" if game.headers["White"] == "engine-a" else "black"
    assert candidate_color == record["candidate_color"]
    board = game.board()
    assert board.fen() == record["start_fen"]
    chain = hashlib.sha256(("initial\0" + board.fen()).encode()).hexdigest()
    expected = []
    bad = record["candidate_bad_move"]
    capture = record["queen_loss_capture"]
    for ply, move in enumerate(game.mainline_moves(), 1):
        if ply > capture["ply"]:
            break
        assert move in board.legal_moves
        san = board.san(move)
        if ply == bad["ply"]:
            assert board.fen() == record["pre_move_fen"]
            assert move.uci() == bad["uci"] and san == bad["san"]
        captured = board.piece_at(move.to_square) if board.is_capture(move) else None
        if board.is_en_passant(move):
            captured = board.piece_at(move.to_square + (-8 if board.turn else 8))
        board.push(move)
        chain = hashlib.sha256((chain + "\0" + str(ply) + "\0" + move.uci() +
                                "\0" + board.fen()).encode()).hexdigest()
        expected.append({"ply": ply, "uci": move.uci(), "san": san,
                         "fen_sha256": hashlib.sha256(board.fen().encode()).hexdigest(),
                         "chain_sha256": chain})
        if ply == capture["ply"]:
            assert move.uci() == capture["uci"] and san == capture["san"]
            assert captured is not None and captured.piece_type == chess.QUEEN
            assert ("white" if captured.color else "black") == capture["captured_color"]
    assert len(expected) == capture["ply"]
    assert expected == record["replay_hash_chain"]


class NnueLossRegressionSuiteTest(unittest.TestCase):
    def test_teacher_verified_v2_replays_all_cases_and_three_capture_material_lines(self):
        suite = ROOT / "tools/nnue_diagnostic_positions_v2.epd"
        provenance_path = ROOT / "tools/nnue_diagnostic_positions_v2.json"
        provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
        cases = load_diagnostics(suite)
        self.assertEqual(len(cases), 12)
        self.assertEqual(provenance["suite"]["sha256"], file_sha256(suite))
        self.assertEqual(provenance["suite"]["position_count"], len(cases))
        self.assertEqual(provenance["teacher"]["name"], "Stockfish 19")
        self.assertEqual(provenance["teacher"]["primary_search_depth"], 4)
        self.assertEqual(set(provenance["positions"]), {case["id"] for case in cases})

        for case in cases:
            record = provenance["positions"][case["id"]]
            board = chess.Board(case["fen"])
            self.assertEqual(record["fen"], case["fen"])
            self.assertEqual(record["best_move"], case["best_move"])
            self.assertEqual(record["acceptable_moves"], case["acceptable_moves"])
            self.assertEqual(record["requested_root_depth"], 4)
            self.assertEqual(record["child_depth"], 3)
            self.assertEqual(record["tolerance_cp"], 20)
            self.assertIn(case["best_move"], case["acceptable_moves"])
            if case["avoid_move"]:
                self.assertNotIn(case["avoid_move"], case["acceptable_moves"])
            if case["id"].startswith("several_ply_material_"):
                replay = board.copy()
                line = record["material_change_reference_line"]
                for move_record in line:
                    move = chess.Move.from_uci(move_record["move"])
                    self.assertIn(move, replay.legal_moves)
                    self.assertIsNotNone(replay.piece_at(move.to_square))
                    replay.push(move)
                self.assertEqual(sum(item["captured_piece"] is not None for item in line), 3)
                self.assertEqual(record["primary_search"]["pv_uci"][:3],
                                 [item["move"] for item in line])

    def test_historical_loss_suite_extends_v2_and_replays_both_candidate_colors(self):
        suite = ROOT / "tools/nnue_loss_regressions_v1.epd"
        provenance_path = ROOT / "tools/nnue_loss_regressions_v1.json"
        base_suite = ROOT / "tools/nnue_diagnostic_positions_v2.epd"
        source_pgn = ROOT / "networks/nnue-continuations/selected.gate-long-classical.pgn"
        provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
        cases = load_diagnostics(suite)
        self.assertEqual(len(cases), 14)
        self.assertTrue(suite.read_text(encoding="utf-8").startswith(
            base_suite.read_text(encoding="utf-8").rstrip()))
        self.assertEqual(provenance["suite"]["sha256"], file_sha256(suite))
        self.assertEqual(provenance["base_suite"]["sha256"], file_sha256(base_suite))
        self.assertEqual(provenance["base_suite"]["suite_version"], 2)
        self.assertEqual(provenance["base_suite"]["kind"],
                         "nnue-diagnostic-suite-teacher-verification")
        self.assertEqual(set(provenance["cases"]), {
            "historical_queen_loss_white", "historical_queen_loss_black"})

        by_id = {case["id"]: case for case in cases}
        for identifier, color in (("historical_queen_loss_white", "white"),
                                  ("historical_queen_loss_black", "black")):
            case = by_id[identifier]
            record = provenance["cases"][identifier]
            start = chess.Board(record["start_fen"])
            self.assertEqual(record["candidate_color"], color)
            self.assertEqual(record["pre_move_fen"], case["fen"])
            self.assertEqual(record["candidate_bad_move"]["uci"], case["avoid_move"])
            self.assertNotIn(case["avoid_move"], case["acceptable_moves"])
            for uci in record["setup_uci"]:
                move = chess.Move.from_uci(uci)
                self.assertIn(move, start.legal_moves)
                start.push(move)
            self.assertEqual(start.fen(), case["fen"])
            bad_move = chess.Move.from_uci(record["candidate_bad_move"]["uci"])
            self.assertIn(bad_move, start.legal_moves)
            start.push(bad_move)
            self.assertEqual(record["stockfish_primary_depth4"]["depth"], 4)
            self.assertGreater(record["stockfish_primary_depth4"]["nodes"], 0)
            avoid_score = record["root_child_verification"]["avoided_move_score"]
            self.assertEqual(avoid_score["move"], case["avoid_move"])
            self.assertEqual(avoid_score["depth"], 3)
            self.assertGreater(avoid_score["nodes"], 0)
            self.assertEqual(avoid_score["units"], "stockfish_search_centipawns")

    def test_embedded_pgn_fixture_checks_game_replay_and_hash_chain(self):
        pgn = """[Event "fixture"]
[Round "1"]
[White "engine-a"]
[Black "engine-b"]
[Result "0-1"]
[SetUp "1"]
[FEN "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2"]

1. Bd3 Nc6 2. Qh5 g6 3. Nc3 gxh5 0-1
"""
        game = chess.pgn.read_game(io.StringIO(pgn))
        board = game.board()
        moves = list(game.mainline_moves())
        chain = hashlib.sha256(("initial\0" + board.fen()).encode()).hexdigest()
        entries = []
        for ply, move in enumerate(moves, 1):
            san = board.san(move)
            board.push(move)
            chain = hashlib.sha256((chain + "\0" + str(ply) + "\0" + move.uci() +
                                    "\0" + board.fen()).encode()).hexdigest()
            entries.append({"ply": ply, "uci": move.uci(), "san": san,
                            "fen_sha256": hashlib.sha256(board.fen().encode()).hexdigest(),
                            "chain_sha256": chain})
        start = game.board()
        pre = start.copy()
        pre.push(moves[0]); pre.push(moves[1])
        record = {
            "source_headers": {key: game.headers[key] for key in
                               ("Round", "White", "Black", "Result", "FEN")},
            "source_game_round": 1, "candidate_color": "white",
            "start_fen": start.fen(), "pre_move_fen": pre.fen(),
            "candidate_bad_move": {"ply": 3, "uci": moves[2].uci(), "san": "Qh5"},
            "queen_loss_capture": {"ply": 6, "uci": moves[5].uci(), "san": "gxh5",
                                    "captured_color": "white"},
            "replay_hash_chain": entries,
        }
        replay_provenance(game, record)
        record["candidate_bad_move"]["uci"] = "e2e4"
        with self.assertRaises(AssertionError):
            replay_provenance(game, record)

    def test_ignored_historical_pgn_matches_recorded_source_replay_when_present(self):
        source_pgn = ROOT / "networks/nnue-continuations/selected.gate-long-classical.pgn"
        if not source_pgn.is_file():
            self.skipTest("historical gate PGN is ignored and absent in this checkout")
        provenance = json.loads((ROOT / "tools/nnue_loss_regressions_v1.json").read_text())
        self.assertEqual(provenance["source_pgn"]["sha256"], file_sha256(source_pgn))
        games = {}
        with source_pgn.open(encoding="utf-8") as stream:
            index = 0
            while game := chess.pgn.read_game(stream):
                index += 1
                for record in provenance["cases"].values():
                    if record["source_pgn_game_index"] == index:
                        games[index] = game
        for record in provenance["cases"].values():
            index = record["source_pgn_game_index"]
            self.assertIn(index, games)
            replay_provenance(games[index], record)


if __name__ == "__main__":
    unittest.main()
