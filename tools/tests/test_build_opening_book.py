import importlib.util
import sys
import tempfile
import types
import unittest
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).parents[2]
SPEC = importlib.util.spec_from_file_location(
    "build_opening_book", ROOT / "tools/build_opening_book.py")
BUILD_OPENING_BOOK = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(BUILD_OPENING_BOOK)


class BuildOpeningBookTest(unittest.TestCase):
    def test_collect_counts_uses_game_board_for_setup_fen(self):
        move = object()

        class Board:
            def __init__(self, fen):
                self._fen = fen
                self.legal_moves = [move]

            def fen(self, **_kwargs):
                return self._fen

            def uci(self, _move):
                return "e2e4"

            def push(self, _move):
                pass

        setup_board = Board("setup w - - 0 1")
        default_board = Board("start w - - 0 1")

        class Game:
            errors = []

            def board(self):
                return setup_board

            def mainline_moves(self):
                return [move]

        games = iter((Game(), None))
        fake_chess = types.SimpleNamespace(
            Board=lambda: default_board,
            pgn=types.SimpleNamespace(read_game=lambda _input: next(games)),
        )
        original_require_dependencies = BUILD_OPENING_BOOK.require_dependencies
        BUILD_OPENING_BOOK.require_dependencies = lambda: fake_chess
        try:
            with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8") as input_file:
                counts = BUILD_OPENING_BOOK.collect_counts(Path(input_file.name), 1)
        finally:
            BUILD_OPENING_BOOK.require_dependencies = original_require_dependencies

        self.assertEqual(
            counts,
            Counter({("setup w - -", "e2e4"): 1}),
        )

    def test_declared_setup_fen_is_used_for_mainline_counts(self):
        if sys.version_info < (3, 11):
            self.skipTest("Python 3.11+ required by build_opening_book")
        try:
            import chess  # noqa: F401
            import chess.pgn  # noqa: F401
        except ModuleNotFoundError:
            self.skipTest("python-chess unavailable")

        pgn = (
            '[Event "non-start"]\n'
            '[SetUp "1"]\n'
            '[FEN "4k3/8/8/8/8/8/4P3/4K3 w - - 0 1"]\n'
            '\n'
            '1. e4 *\n'
        )
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8") as input_file:
            input_file.write(pgn)
            input_file.flush()
            counts = BUILD_OPENING_BOOK.collect_counts(Path(input_file.name), 1)

        self.assertEqual(
            counts,
            Counter({
                ("4k3/8/8/8/8/8/4P3/4K3 w - -", "e2e4"): 1,
            }),
        )


if __name__ == "__main__":
    unittest.main()
