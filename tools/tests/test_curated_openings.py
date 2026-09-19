import unittest
from pathlib import Path

ROOT = Path(__file__).parents[2]
SNAPSHOT = ROOT / "tools" / "curated_lichess_openings.pgn"
SOURCE_URL = "https://github.com/lichess-org/chess-openings"
EVENT = "Lichess chess-openings curated snapshot"
SNAPSHOT_COMMIT = "4b8622759e7ae6f93f011cc6c83a3823401ab45e"
SNAPSHOT_DATE = "2026-09-17"
EXPECTED_FIRST_MOVES = {"e2e4", "d2d4", "c2c4", "g1f3"}
EXPECTED_RECORDS = {
    ("e2e4 e7e5 g1f3 b8c6 f1c4 f8c5", "Italian Game: Giuoco Piano", "C50"),
    ("e2e4 e7e5 g1f3 b8c6 f1b5 a7a6", "Ruy Lopez: Morphy Defense", "C70"),
    ("e2e4 e7e5 g1f3 b8c6 d2d4 e5d4", "Scotch Game", "C44"),
    ("e2e4 c7c5 g1f3 b8c6 d2d4 c5d4", "Sicilian Defense: Open", "B32"),
    ("e2e4 e7e6 d2d4 d7d5 b1c3 g8f6", "French Defense: Classical Variation", "C11"),
    ("e2e4 c7c6 d2d4 d7d5 b1c3 d5e4", "Caro-Kann Defense", "B15"),
    ("e2e4 d7d5 e4d5 d8d5 b1c3 d5d8", "Scandinavian Defense: Valencian Variation", "B01"),
    ("e2e4 d7d6 d2d4 g8f6 b1c3 g7g6", "Pirc Defense", "B07"),
    ("e2e4 g8f6 e4e5 f6d5 d2d4 d7d6", "Alekhine Defense", "B03"),
    ("d2d4 d7d5 c2c4 e7e6 b1c3 g8f6", "Queen's Gambit Declined: Normal Defense", "D35"),
    ("d2d4 d7d5 c2c4 c7c6 g1f3 g8f6 c1g5", "Slav Defense: Bonet Gambit", "D11"),
    ("d2d4 d7d5 c2c4 d5c4 g1f3 g8f6", "Queen's Gambit Accepted", "D23"),
    ("d2d4 g8f6 c2c4 g7g6 b1c3 f8g7 g1f3 e8g8 e2e3 d7d6 f1e2 c7c6", "King's Indian Defense: Semi-Classical Variation, Benoni Variation", "E60"),
    ("d2d4 g8f6 c2c4 e7e6 b1c3 f8b4", "Nimzo-Indian Defense", "E20"),
    ("d2d4 g8f6 c2c4 e7e6 g1f3 b7b6", "Queen's Indian Defense", "E12"),
    ("d2d4 g8f6 c2c4 g7g6 b1c3 d7d5", "Grünfeld Defense", "D80"),
    ("d2d4 g8f6 c2c4 e7e6 g2g3 d7d5", "Catalan Opening", "E00"),
    ("d2d4 f7f5 c2c4 g8f6 g2g3 e7e6 f1g2", "Dutch Defense: Classical Variation", "A90"),
    ("d2d4 g8f6 c2c4 c7c5 d4d5 e7e6", "Benoni Defense: Modern Variation", "A60"),
    ("d2d4 d7d5 g1f3 g8f6 c1f4", "Queen's Pawn Game: London System", "D02"),
    ("c2c4 e7e5 b1c3 g8f6 g1f3 b8c6", "English Opening: King's English Variation, Four Knights Variation", "A28"),
    ("c2c4 c7c5 b1c3 b8c6 g2g3", "English Opening: Symmetrical Variation, Two Knights, Fianchetto Variation", "A36"),
    ("g1f3 d7d5 g2g3 g8f6 f1g2 e7e6 e1g1 f8e7 c2c4 e8g8 b2b3 c7c5", "English Opening: Agincourt Defense, Neo-Catalan Declined", "A14"),
    ("g1f3 g8f6 g2g3 g7g6 f1g2 f8g7 e1g1 e8g8 d2d3 d7d5", "King's Indian Attack: Wahls Defense", "A05"),
}


class CuratedOpeningsTest(unittest.TestCase):
    def test_snapshot_is_legal_broad_and_shallow(self):
        self.assertTrue(SNAPSHOT.is_file(), f"missing curated source: {SNAPSHOT}")
        import chess
        import chess.pgn

        game_count = 0
        first_moves = set()
        with SNAPSHOT.open(encoding="utf-8") as input_file:
            records = set()
            while (game := chess.pgn.read_game(input_file)) is not None:
                game_count += 1
                self.assertEqual(game.errors, [], game.errors)
                self.assertEqual(game.headers.get("Event"), EVENT)
                self.assertEqual(game.headers.get("Site"), SOURCE_URL)
                self.assertEqual(game.headers.get("License"), "CC0")
                self.assertEqual(game.headers.get("SnapshotCommit"), SNAPSHOT_COMMIT)
                self.assertEqual(game.headers.get("SnapshotDate"), SNAPSHOT_DATE)
                self.assertTrue(game.headers.get("Opening"))
                self.assertRegex(game.headers.get("ECO", ""), r"^[A-E][0-9]{2}$")

                board = game.board()
                self.assertEqual(game.headers.get("SetUp"), None)
                self.assertEqual(game.headers.get("FEN"), None)
                self.assertEqual(board, chess.Board())
                first_move = None
                plies = 0
                moves = []
                for move in game.mainline_moves():
                    self.assertIn(move, board.legal_moves)
                    if first_move is None:
                        first_move = board.uci(move)
                    moves.append(board.uci(move))
                    board.push(move)
                    plies += 1

                self.assertIsNotNone(first_move)
                self.assertGreater(plies, 0)
                self.assertLessEqual(plies, 12)
                first_moves.add(first_move)
                records.add((" ".join(moves), game.headers["Opening"], game.headers["ECO"]))

        self.assertEqual(game_count, 24)
        self.assertTrue(EXPECTED_FIRST_MOVES <= first_moves)
        self.assertEqual(records, EXPECTED_RECORDS)


if __name__ == "__main__":
    unittest.main()
