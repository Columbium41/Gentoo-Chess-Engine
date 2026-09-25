import io
import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import training.selfplay as selfplay_module
from training.selfplay import (
    SELFPLAY_SOURCE,
    SelfPlayProcessError,
    SelfPlayProtocolError,
    SelfPlayTimeout,
    UciEngine,
    _publish_files,
    mix_records,
    parse_legal_move,
    run_selfplay,
)
from training.nnue.sample_positions import zobrist_key

try:
    import chess
    import chess.pgn
except ModuleNotFoundError:
    chess = None


class SelfPlayTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.directory.cleanup()

    def make_engine(self, body: str) -> Path:
        path = Path(self.directory.name) / "fake-engine.py"
        path.write_text(
            "#!/usr/bin/env python3\n"
            "import sys\n"
            "for raw_command in sys.stdin:\n"
            "    command = raw_command.strip()\n"
            "    if command == 'uci':\n"
            "        print('id name Fake Selfplay 1.0', flush=True)\n"
            "        print('id author test', flush=True)\n"
            "        print('uciok', flush=True)\n"
            "    elif command == 'isready':\n"
            "        print('readyok', flush=True)\n"
            "    elif command.startswith('go depth '):\n"
            + body
            + "    elif command == 'quit':\n"
            "        break\n",
            encoding="utf-8",
        )
        path.chmod(0o755)
        return path

    def make_game_engine(self, moves: list[str], marker: Path | None = None) -> Path:
        path = Path(self.directory.name) / "fake-game-engine.py"
        marker_setup = (
            f"with open({str(marker)!r}, 'a', encoding='utf-8') as marker_file:\n"
            "    marker_file.write('started\\n')\n"
            if marker is not None
            else ""
        )
        path.write_text(
            "#!/usr/bin/env python3\n"
            "import sys\n"
            f"moves = {moves!r}\n"
            "move_index = 0\n"
            + marker_setup
            + "for raw_command in sys.stdin:\n"
            "    command = raw_command.strip()\n"
            "    if command == 'uci':\n"
            "        print('id name Fake Game Engine 1.0', flush=True)\n"
            "        print('uciok', flush=True)\n"
            "    elif command == 'isready':\n"
            "        print('readyok', flush=True)\n"
            "    elif command.startswith('go depth '):\n"
            "        print('bestmove ' + moves[move_index], flush=True)\n"
            "        move_index += 1\n"
            "    elif command == 'quit':\n"
            "        break\n",
            encoding="utf-8",
        )
        path.chmod(0o755)
        return path

    def make_teacher(self) -> Path:
        path = Path(self.directory.name) / "fake-teacher.py"
        path.write_text(
            "#!/usr/bin/env python3\n"
            "import sys\n"
            "for raw_command in sys.stdin:\n"
            "    command = raw_command.strip()\n"
            "    if command == 'uci':\n"
            "        print('id name Fake Teacher 1.0', flush=True)\n"
            "        print('uciok', flush=True)\n"
            "    elif command == 'isready':\n"
            "        print('readyok', flush=True)\n"
            "    elif command.startswith('go depth '):\n"
            "        depth = command.split()[-1]\n"
            "        print('info depth ' + depth + ' score cp 100', flush=True)\n"
            "        print('bestmove e2e4', flush=True)\n"
            "    elif command == 'quit':\n"
            "        break\n",
            encoding="utf-8",
        )
        path.chmod(0o755)
        return path

    def test_engine_search_and_context_cleanup(self):
        engine_path = self.make_engine("        print('bestmove e2e4', flush=True)\n")

        with UciEngine(engine_path, timeout=1.0) as engine:
            self.assertEqual(engine.search("startpos", 3), "e2e4")
            self.assertEqual(engine.identity()["name"], "Fake Selfplay 1.0")

        self.assertIsNotNone(engine.process)
        self.assertIsNotNone(engine.process.poll())

    def test_engine_crash_is_explicit(self):
        engine_path = self.make_engine("        raise SystemExit(7)\n")

        with self.assertRaises(SelfPlayProcessError):
            with UciEngine(engine_path, timeout=2.0) as engine:
                engine.search("startpos", 3)

    def test_illegal_bestmove_is_rejected_by_board_boundary(self):
        class Board:
            legal_moves = {"e2e4"}

            def parse_uci(self, token):
                if token not in self.legal_moves:
                    raise ValueError("illegal move")
                return token

        with self.assertRaises(SelfPlayProtocolError):
            parse_legal_move(Board(), "a1a1")

    def test_engine_timeout_is_explicit_and_child_is_reaped(self):
        engine_path = self.make_engine(
            "        import time\n"
            "        time.sleep(2.0)\n"
        )

        engine = UciEngine(engine_path, timeout=0.1)
        with self.assertRaises(SelfPlayTimeout):
            with engine:
                engine.search("startpos", 3)

        self.assertIsNotNone(engine.process)
        self.assertIsNotNone(engine.process.poll())

    def test_partial_output_cannot_bypass_search_timeout(self):
        engine_path = self.make_engine(
            "        import time\n"
            "        sys.stdout.write('bestmove e2e4')\n"
            "        sys.stdout.flush()\n"
            "        time.sleep(0.2)\n"
            "        raise SystemExit(0)\n"
        )

        with self.assertRaises(SelfPlayTimeout):
            with UciEngine(engine_path, timeout=0.05) as engine:
                engine.search("startpos", 3)

    def test_malformed_bestmove_prefix_is_rejected(self):
        engine_path = self.make_engine(
            "        print('bestmovex e2e4', flush=True)\n"
        )

        with self.assertRaises(SelfPlayProtocolError):
            with UciEngine(engine_path, timeout=1.0) as engine:
                engine.search("startpos", 3)

    def test_mix_records_deduplicates_then_balances_source_and_phase(self):
        selfplay = [
            {"zobrist": 1, "source": SELFPLAY_SOURCE, "phase": "opening"},
            {"zobrist": 2, "source": SELFPLAY_SOURCE, "phase": "endgame"},
            {"zobrist": 3, "source": SELFPLAY_SOURCE, "phase": "endgame"},
        ]
        master = [
            {"zobrist": 1, "source": 1, "phase": "opening"},
            {"zobrist": 4, "source": 1, "phase": "opening"},
            {"zobrist": 5, "source": 1, "phase": "endgame"},
        ]

        mixed = mix_records(selfplay, master, seed=7)

        self.assertEqual(len(mixed), len({record["zobrist"] for record in mixed}))
        counts = {}
        for record in mixed:
            key = (record["source"], record["phase"])
            counts[key] = counts.get(key, 0) + 1
        self.assertEqual(
            counts,
            {
                (SELFPLAY_SOURCE, "opening"): 1,
                (SELFPLAY_SOURCE, "endgame"): 1,
                (1, "opening"): 1,
                (1, "endgame"): 1,
            },
        )

    @unittest.skipUnless(chess is not None, "python-chess is required")
    def test_mix_records_deduplicates_fen_and_zobrist_representations(self):
        board = chess.Board()
        fen = board.fen(en_passant="fen")
        key = zobrist_key(board)

        mixed = mix_records(
            [
                {
                    "fen": fen,
                    "zobrist": key,
                    "source": SELFPLAY_SOURCE,
                    "phase": "opening",
                }
            ],
            [{"fen": fen, "source": 1, "phase": "opening"}],
        )

        self.assertEqual(len(mixed), 1)

    def test_publish_files_rolls_back_when_a_late_replace_fails(self):
        root = Path(self.directory.name)
        targets = [root / name for name in ("positions", "games", "manifest")]
        temporary = [root / f".{name}.tmp" for name in ("positions", "games", "manifest")]
        for target, staged in zip(targets, temporary):
            target.write_text(f"old-{target.name}", encoding="utf-8")
            staged.write_text(f"new-{target.name}", encoding="utf-8")

        real_replace = selfplay_module.os.replace
        calls = 0

        def fail_on_fifth_replace(source, destination):
            nonlocal calls
            calls += 1
            if calls == 5:
                raise OSError("simulated publish failure")
            return real_replace(source, destination)

        with patch.object(selfplay_module.os, "replace", side_effect=fail_on_fifth_replace):
            with self.assertRaises(OSError):
                _publish_files(list(zip(temporary, targets)))

        self.assertEqual(
            [target.read_text(encoding="utf-8") for target in targets],
            [f"old-{target.name}" for target in targets],
        )

    @unittest.skipUnless(
        chess is not None and sys.version_info >= (3, 11),
        "python-chess and Python 3.11 are required for PGN self-play tests",
    )
    def test_run_selfplay_writes_replayable_labeled_shard(self):
        engine = self.make_game_engine(["e2e4", "e7e5", "g1f3", "b8c6"])
        teacher = self.make_teacher()
        root = Path(self.directory.name)
        output = root / "positions.jsonl"
        pgn = root / "games.pgn"
        manifest = root / "shard.manifest.json"
        network = root / "candidate.nnue"
        master = root / "master.jsonl"
        network.write_bytes(b"fake network")
        master.write_text("", encoding="utf-8")

        payload = run_selfplay(
            engine,
            games=1,
            depth=2,
            timeout=1.0,
            max_plies=4,
            seed=7,
            output=output,
            pgn=pgn,
            manifest=manifest,
            min_ply=0,
            teacher_path=teacher,
            teacher_depth=2,
            teacher_timeout=1.0,
            nnue_file=network,
            master_positions=master,
        )

        records = [json.loads(line) for line in output.read_text().splitlines()]
        manifest_payload = json.loads(manifest.read_text())
        game = chess.pgn.read_game(io.StringIO(pgn.read_text()))
        self.assertEqual(payload["record_count"], 5)
        self.assertEqual(len(records), 5)
        self.assertTrue(all("target" in record for record in records))
        self.assertEqual(len(list(game.mainline_moves())), 4)
        self.assertEqual(manifest_payload["teacher"]["identity"]["name"], "Fake Teacher 1.0")
        self.assertEqual(
            manifest_payload["teacher"]["score_contract"]["perspective"],
            "side_to_move",
        )
        self.assertEqual(manifest_payload["selfplay"]["configuration"]["depth"], 2)
        self.assertEqual(
            manifest_payload["selfplay"]["configuration"]["nnue_file_sha256"],
            hashlib.sha256(network.read_bytes()).hexdigest(),
        )
        self.assertEqual(
            manifest_payload["mixing"]["master_positions_sha256"],
            hashlib.sha256(master.read_bytes()).hexdigest(),
        )
        self.assertEqual(manifest_payload["replay"]["game_seeds"], [7])
        self.assertEqual(manifest_payload["replay"]["start_fen"], "startpos")

    @unittest.skipUnless(
        chess is not None and sys.version_info >= (3, 11),
        "python-chess and Python 3.11 are required for PGN self-play tests",
    )
    def test_same_seed_replays_with_one_process_per_game(self):
        root = Path(self.directory.name)
        marker = root / "processes.txt"
        engine = self.make_game_engine(["e2e4", "e7e5"], marker)

        first = root / "first"
        second = root / "second"
        run_selfplay(
            engine,
            games=2,
            depth=1,
            timeout=1.0,
            max_plies=2,
            min_ply=0,
            seed=19,
            output=first / "positions.jsonl",
            pgn=first / "games.pgn",
            manifest=first / "manifest.json",
        )
        run_selfplay(
            engine,
            games=2,
            depth=1,
            timeout=1.0,
            max_plies=2,
            min_ply=0,
            seed=19,
            output=second / "positions.jsonl",
            pgn=second / "games.pgn",
            manifest=second / "manifest.json",
        )

        self.assertEqual(len(marker.read_text(encoding="utf-8").splitlines()), 4)
        self.assertEqual(
            (first / "positions.jsonl").read_bytes(),
            (second / "positions.jsonl").read_bytes(),
        )
        self.assertEqual(
            (first / "games.pgn").read_bytes(),
            (second / "games.pgn").read_bytes(),
        )

    @unittest.skipUnless(
        chess is not None and sys.version_info >= (3, 11),
        "python-chess and Python 3.11 are required for PGN self-play tests",
    )
    def test_selfplay_stops_before_search_on_early_mate(self):
        engine = self.make_engine("        raise SystemExit('search should not run')\n")
        root = Path(self.directory.name)

        payload = run_selfplay(
            engine,
            depth=1,
            timeout=1.0,
            max_plies=4,
            output=root / "positions.jsonl",
            pgn=root / "games.pgn",
            manifest=root / "manifest.json",
            min_ply=1,
            start_fen="7k/6Q1/6K1/8/8/8/8/8 b - - 0 1",
        )

        self.assertEqual(payload["games"][0]["termination"], "checkmate")
        self.assertEqual(payload["games"][0]["plies"], 0)
        self.assertEqual(payload["record_count"], 0)

    @unittest.skipUnless(
        chess is not None and sys.version_info >= (3, 11),
        "python-chess and Python 3.11 are required for PGN self-play tests",
    )
    def test_failed_game_does_not_publish_partial_shard(self):
        engine = self.make_engine("        print('bestmove a1a1', flush=True)\n")
        root = Path(self.directory.name)
        output = root / "positions.jsonl"
        pgn = root / "games.pgn"
        manifest = root / "manifest.json"

        with self.assertRaises(SelfPlayProtocolError):
            run_selfplay(
                engine,
                depth=1,
                timeout=1.0,
                max_plies=2,
                output=output,
                pgn=pgn,
                manifest=manifest,
            )

        self.assertFalse(output.exists())
        self.assertFalse(pgn.exists())
        self.assertFalse(manifest.exists())


if __name__ == "__main__":
    unittest.main()
