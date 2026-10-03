"""Self-play history policy (S30-16) and sampled-ply convention (S30-17)."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import chess
import chess.pgn

from training.augment_positions import augment_records
from training.nnue.sample_positions import (
    SAMPLE_POLICY_VERSION,
    game_ply_of,
    sample_positions,
    zobrist_key,
)
from training.import_pgn import ImportedGame
from training.selfplay import HISTORY_POLICY, run_selfplay

ROOT = Path(__file__).resolve().parents[2]
WHITE_ROOT = "r4rk1/pp3ppp/2n1b3/3p4/3P4/2N1B3/PP3PPP/R4RK1 w - - 0 17"
BLACK_ROOT = "r4rk1/pp3ppp/2n1b3/3p4/3P4/2N1B3/PP3PPP/R4RK1 b - - 0 17"
CYCLE = ["g1f3", "g8f6", "f3g1", "f6g8"]


class SelfPlayHistoryTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)

    def tearDown(self):
        self.directory.cleanup()

    def make_engine(self, script=None):
        """Fake engine that logs commands and plays a script or the first legal move.

        It rebuilds a python-chess board from each position command so its own
        repetition view reflects exactly the history it was sent.
        """
        log = self.root / "commands.log"
        path = self.root / "history-engine.py"
        path.write_text(
            f"#!{sys.executable}\n"
            "import sys, chess\n"
            f"script = {script!r}\n"
            f"log = open({str(log)!r}, 'a', encoding='utf-8')\n"
            "board = chess.Board()\n"
            "count = 0\n"
            "for raw in sys.stdin:\n"
            "    command = raw.strip()\n"
            "    if command == 'uci':\n"
            "        print('id name History Fake', flush=True); print('uciok', flush=True)\n"
            "    elif command == 'isready':\n"
            "        print('info string build type Release identity " + "c" * 64 + "', flush=True)\n"
            "        print('info string evaluator classical', flush=True)\n"
            "        print('readyok', flush=True)\n"
            "    elif command.startswith('position '):\n"
            "        head, _, moves = command[len('position '):].partition(' moves ')\n"
            "        board = chess.Board() if head == 'startpos' else chess.Board(head[len('fen '):])\n"
            "        for token in moves.split():\n"
            "            board.push_uci(token)\n"
            "        log.write(command + '\\n')\n"
            "        log.write('#rep3 ' + str(int(board.can_claim_threefold_repetition())) + '\\n')\n"
            "        log.flush()\n"
            "    elif command.startswith('go depth '):\n"
            "        move = script[len(board.move_stack) % len(script)] if script else sorted(m.uci() for m in board.legal_moves)[0]\n"
            "        print('bestmove ' + move, flush=True)\n"
            "    elif command == 'quit':\n"
            "        break\n",
            encoding="utf-8",
        )
        path.chmod(0o755)
        return path, log

    def play(self, engine, name, **kwargs):
        options = dict(games=1, depth=1, timeout=5.0, min_ply=0, seed=5)
        options.update(kwargs)
        payload = run_selfplay(
            engine, output=self.root / f"{name}.jsonl", pgn=self.root / f"{name}.pgn",
            manifest=self.root / f"{name}.manifest.json", **options,
        )
        records = [json.loads(line) for line in (self.root / f"{name}.jsonl").read_text().splitlines()]
        return payload, records, json.loads((self.root / f"{name}.manifest.json").read_text())

    def pgn_moves(self, name):
        with (self.root / f"{name}.pgn").open(encoding="utf-8") as source:
            return [m.uci() for m in chess.pgn.read_game(source).mainline_moves()]

    @staticmethod
    def positions(log):
        lines = log.read_text().splitlines()
        return [line for line in lines if line.startswith("position ")], \
            [int(line.split()[1]) for line in lines if line.startswith("#rep3")]

    def test_startpos_receives_full_history_and_matches_python_on_reversible_cycle(self):
        engine, log = self.make_engine(CYCLE)
        payload, records, manifest = self.play(
            engine, "cycle", opening_policy="none", max_plies=40,
        )
        game = payload["games"][0]
        self.assertEqual(game["termination"], "threefold repetition")
        self.assertEqual(game["plies"], 7)
        commands, claimable = self.positions(log)
        self.assertEqual(commands[0], "position startpos")
        for index, command in enumerate(commands):
            moves = command.split(" moves ")[1].split() if " moves " in command else []
            self.assertEqual(moves, (CYCLE * 3)[:index])
        # The engine's repetition view over the sent history equals Python's.
        board = chess.Board()
        expected = [0]
        for token in (CYCLE * 3)[:6]:
            board.push_uci(token)
            expected.append(int(board.can_claim_threefold_repetition()))
        self.assertEqual(claimable, expected)
        self.assertEqual(len(commands), 7)
        # Python adjudicates the claimable repetition after the final engine move.
        board.push_uci((CYCLE * 3)[6])
        self.assertTrue(board.can_claim_threefold_repetition())
        self.assertFalse(any(claimable))
        self.assertEqual(manifest["selfplay"]["configuration"]["history_policy"], HISTORY_POLICY)
        self.assertEqual(manifest["replay"]["history_policy"], HISTORY_POLICY)
        self.assertEqual(manifest["selfplay"]["sample_policy"]["version"], SAMPLE_POLICY_VERSION)
        self.assertEqual(manifest["run_record"]["config"]["history_policy"], HISTORY_POLICY)
        self.assertEqual(self.pgn_moves("cycle"), (CYCLE * 2)[:7])

    def test_opening_prefix_is_included_in_history(self):
        engine, log = self.make_engine()
        payload, _records, _manifest = self.play(engine, "prefix", games=2, max_plies=3)
        commands, _ = self.positions(log)
        for game in payload["games"]:
            prefix = game["opening_prefix"]
            self.assertTrue(prefix)
        self.assertTrue(all(c.startswith("position startpos moves ") for c in commands))
        first_prefix = payload["games"][0]["opening_prefix"]
        self.assertTrue(any(c == "position startpos moves " + " ".join(first_prefix) for c in commands))
        for command in commands:
            board = chess.Board()
            for token in command.split(" moves ")[1].split():
                board.push_uci(token)  # every sent move is legal in sequence

    def test_custom_fen_root_sends_fen_and_moves(self):
        engine, log = self.make_engine()
        payload, records, _manifest = self.play(
            engine, "custom", max_plies=3, start_fen=WHITE_ROOT,
        )
        commands, _ = self.positions(log)
        self.assertEqual(commands[0], f"position fen {WHITE_ROOT}")
        self.assertEqual(len(commands), 3)
        game_moves = self.pgn_moves("custom")
        for index, command in enumerate(commands):
            self.assertEqual(command.split(" moves ")[1].split() if index else [], game_moves[:index])
        self.assertEqual(payload["games"][0]["root_ply_offset"], 32)

    def test_shards_are_byte_identical_under_history_policy(self):
        engine, _log = self.make_engine()
        _a, _r, _m = self.play(engine, "one", games=3, max_plies=4)
        self.play(engine, "two", games=3, max_plies=4)
        for suffix in (".jsonl", ".pgn"):
            self.assertEqual((self.root / f"one{suffix}").read_bytes(),
                             (self.root / f"two{suffix}").read_bytes())

    def test_custom_roots_keep_root_relative_ply_and_record_game_ply(self):
        for fen, offset in ((WHITE_ROOT, 32), (BLACK_ROOT, 33)):
            with self.subTest(fen=fen):
                self.assertEqual(game_ply_of(chess.Board(fen)), offset)
                engine, _log = self.make_engine()
                payload, records, manifest = self.play(
                    engine, f"root{offset}", max_plies=3, start_fen=fen,
                )
                self.assertEqual([r["ply"] for r in records], [0, 1, 2, 3])
                self.assertEqual([r["game_ply"] for r in records], [offset + i for i in range(4)])
                self.assertTrue(all(r["root_ply_offset"] == offset for r in records))
                self.assertEqual(payload["games"][0]["root_ply_offset"], offset)
                # Phase follows the game ply, not the plies since the root.
                self.assertEqual({r["phase"] for r in records}, {"middlegame"})
                for record in records:
                    self.assertEqual(chess.Board(record["fen"]).fullmove_number,
                                     (record["game_ply"] // 2) + 1)
                self.assertEqual(manifest["selfplay"]["sample_policy"]["version"], 2)

    def test_custom_root_sampling_interval_is_relative_to_root(self):
        engine, _log = self.make_engine()
        _p, records, _m = self.play(
            engine, "interval", max_plies=5, start_fen=BLACK_ROOT, min_ply=1, sample_every=2,
        )
        self.assertEqual([r["ply"] for r in records], [1, 3, 5])
        self.assertEqual([r["game_ply"] for r in records], [34, 36, 38])

    def test_startpos_ply_and_game_ply_agree(self):
        engine, _log = self.make_engine()
        payload, records, _m = self.play(engine, "start", max_plies=4)
        self.assertTrue(all(r["root_ply_offset"] == 0 and r["game_ply"] == r["ply"] for r in records))
        self.assertEqual([r["ply"] for r in records][0], len(payload["games"][0]["opening_prefix"]))
        self.assertIn("opening", {r["phase"] for r in records})

    def test_master_sampling_and_continuations_use_the_same_convention(self):
        board = chess.Board(BLACK_ROOT)
        move = next(iter(board.legal_moves)).uci()
        game = ImportedGame(game_id="m", headers={}, moves=(move,), initial_fen=BLACK_ROOT)
        records = sample_positions([game], min_ply=0)
        self.assertEqual([(r.ply, r.root_ply_offset, r.game_ply) for r in records],
                         [(0, 33, 33), (1, 33, 34)])
        self.assertTrue(all(r.phase == "middlegame" for r in records))
        parent = {
            "game_id": "p", "fen": records[1].fen, "ply": records[1].ply,
            "zobrist": records[1].zobrist, "source": 1, "phase": records[1].phase,
        }
        children = augment_records([parent], seed=3)
        self.assertTrue(children)
        for child in children:
            expected = len(child["moves"])
            self.assertEqual(child["ply"], 1 + expected)
            self.assertEqual(child["game_ply"], 34 + expected)
            self.assertEqual(child["root_ply_offset"], 33)
            self.assertEqual(child["game_ply"], game_ply_of(chess.Board(child["fen"])))
            self.assertEqual(child["phase"], "middlegame")


@unittest.skipUnless((ROOT / "build" / "chess_engine").exists(), "build/chess_engine is required")
class RealEngineHistoryTest(unittest.TestCase):
    def test_real_engine_accepts_full_history_from_startpos_and_custom_fen(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name, kwargs in (("start", {}), ("fen", {"start_fen": WHITE_ROOT})):
                payload = run_selfplay(
                    ROOT / "build" / "chess_engine", games=1, depth=1, timeout=20.0,
                    max_plies=8, min_ply=0, seed=9, output=root / f"{name}.jsonl",
                    pgn=root / f"{name}.pgn", manifest=root / f"{name}.manifest.json",
                    **kwargs,
                )
                game = payload["games"][0]
                self.assertEqual(game["plies"] - len(game["opening_prefix"]), 8)
                self.assertEqual(game["root_ply_offset"], 32 if kwargs else 0)


if __name__ == "__main__":
    unittest.main()
