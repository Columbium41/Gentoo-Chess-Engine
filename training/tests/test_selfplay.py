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
    SelfPlayEvaluatorFallback,
    SelfPlayProcessError,
    SelfPlayProtocolError,
    SelfPlayTimeout,
    UciEngine,
    _publish_files,
    mix_records,
    mix_records_with_audit,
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

    def assert_samples_match_pgn(self, pgn_path, records):
        by_game = {}
        with Path(pgn_path).open(encoding="utf-8") as source:
            while (game := chess.pgn.read_game(source)) is not None:
                board = game.board()
                snapshots = {0: (board.fen(en_passant="fen"), zobrist_key(board))}
                for ply, move in enumerate(game.mainline_moves(), 1):
                    self.assertIn(move, board.legal_moves)
                    board.push(move)
                    snapshots[ply] = (board.fen(en_passant="fen"), zobrist_key(board))
                by_game[game.headers["GameId"]] = snapshots
        for record in records:
            snapshot = by_game[record["game_id"]].get(record["ply"])
            self.assertIsNotNone(snapshot, f"missing PGN ply {record['ply']} for {record['game_id']}")
            self.assertEqual(record["fen"], snapshot[0])
            self.assertEqual(record["zobrist"], snapshot[1])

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
            "        print('info string build type Release identity " + "a" * 64 + "', flush=True)\n"
            "        print('info string evaluator classical', flush=True)\n"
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
            "        print('info string build type Release identity " + "a" * 64 + "', flush=True)\n"
            "        print('info string evaluator classical', flush=True)\n"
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

    def make_board_aware_engine(self) -> Path:
        path = Path(self.directory.name) / "board-aware-engine.py"
        path.write_text(
            f"#!{sys.executable}\n"
            "import sys, chess\n"
            "board = chess.Board()\n"
            "network = ''\n"
            "for raw_command in sys.stdin:\n"
            "    command = raw_command.strip()\n"
            "    if command == 'uci':\n"
            "        print('id name Board Aware Fake', flush=True)\n"
            "        print('option name NNUEFile type string default <empty>', flush=True)\n"
            "        print('uciok', flush=True)\n"
            "    elif command.startswith('setoption name NNUEFile value '):\n"
            "        network = command.split(' value ', 1)[1]\n"
            "    elif command == 'isready':\n"
            "        print('info string build type Release identity " + "b" * 64 + "', flush=True)\n"
            "        if network:\n"
            "            print('info string evaluator nnue file ' + network, flush=True)\n"
            "        else:\n"
            "            print('info string evaluator classical', flush=True)\n"
            "        print('readyok', flush=True)\n"
            "    elif command.startswith('position '):\n"
            "        head, _, moves = command[len('position '):].partition(' moves ')\n"
            "        board = chess.Board() if head == 'startpos' else chess.Board(head[len('fen '):])\n"
            "        for token in moves.split():\n"
            "            board.push_uci(token)\n"
            "    elif command.startswith('go depth '):\n"
            "        print('bestmove ' + sorted(move.uci() for move in board.legal_moves)[0], flush=True)\n"
            "    elif command == 'quit':\n"
            "        break\n",
            encoding="utf-8",
        )
        path.chmod(0o755)
        return path

    def make_status_engine(self, mode: str) -> Path:
        """Board-aware NNUE fake that reports evaluator_status records.

        mode: healthy | mid (fallback record before 2nd bestmove) |
        silent (counter becomes nonzero but no per-search record).
        """
        path = Path(self.directory.name) / f"status-engine-{mode}.py"
        path.write_text(
            f"#!{sys.executable}\n"
            "import sys, chess\n"
            f"mode = {mode!r}\n"
            "board = chess.Board()\n"
            "network = ''\n"
            "searches = 0\n"
            "for raw_command in sys.stdin:\n"
            "    command = raw_command.strip()\n"
            "    if command == 'uci':\n"
            "        print('id name Status Fake', flush=True)\n"
            "        print('option name NNUEFile type string default <empty>', flush=True)\n"
            "        print('uciok', flush=True)\n"
            "    elif command.startswith('setoption name NNUEFile value '):\n"
            "        network = command.split(' value ', 1)[1]\n"
            "    elif command == 'isready':\n"
            "        bad = mode != 'healthy' and searches >= 2\n"
            "        backend = 'classical_fallback' if bad else 'nnue'\n"
            "        print('info string evaluator_status backend ' + backend + ' fallback_evals ' + ('5' if bad else '0'), flush=True)\n"
            "        print('info string build type Release identity " + "c" * 64 + "', flush=True)\n"
            "        print('info string evaluator nnue file ' + network, flush=True)\n"
            "        print('readyok', flush=True)\n"
            "    elif command.startswith('position '):\n"
            "        head, _, moves = command[len('position '):].partition(' moves ')\n"
            "        board = chess.Board() if head == 'startpos' else chess.Board(head[len('fen '):])\n"
            "        for token in moves.split():\n"
            "            board.push_uci(token)\n"
            "    elif command.startswith('go depth '):\n"
            "        searches += 1\n"
            "        if mode == 'mid' and searches == 2:\n"
            "            print('info string evaluator_status backend classical_fallback fallback_evals 1', flush=True)\n"
            "        print('bestmove ' + sorted(move.uci() for move in board.legal_moves)[0], flush=True)\n"
            "    elif command == 'quit':\n"
            "        break\n",
            encoding="utf-8",
        )
        path.chmod(0o755)
        return path

    def _play_status(self, mode):
        network = Path(self.directory.name) / "net.nnue"
        network.write_bytes(b"net")
        return selfplay_module.play_game(
            self.make_status_engine(mode), max_plies=4, timeout=5.0,
            engine_options={"NNUEFile": str(network)})

    def test_nnue_selfplay_rejects_fallback_during_search(self):
        with self.assertRaises(SelfPlayEvaluatorFallback):
            self._play_status("mid")

    def test_nnue_selfplay_rejects_fallback_found_only_by_post_run_check(self):
        with self.assertRaisesRegex(SelfPlayEvaluatorFallback, "fallback"):
            self._play_status("silent")

    def test_healthy_nnue_selfplay_records_post_run_status(self):
        game = self._play_status("healthy")
        self.assertEqual(game["activation"]["post_run_backend"], "nnue")
        self.assertEqual(game["activation"]["post_run_fallback_evals"], 0)
        self.assertEqual(game["activation"]["status"], "confirmed")

    def test_nnue_selfplay_cli_rejects_with_exit_3_and_no_output(self):
        network = Path(self.directory.name) / "net2.nnue"
        network.write_bytes(b"net")
        engine = self.make_status_engine("mid")
        out = Path(self.directory.name) / "cli-fallback.jsonl"
        with patch.object(selfplay_module, "run_selfplay",
                          side_effect=SelfPlayEvaluatorFallback("boom")), \
             patch("sys.stderr", new_callable=io.StringIO) as err:
            code = selfplay_module.main(["--engine", str(engine), "--output", str(out)])
        self.assertEqual(code, 3)
        self.assertIn("REJECTED", err.getvalue())
        self.assertFalse(out.exists())

    def make_teacher(self) -> Path:
        path = Path(self.directory.name) / "fake-teacher.py"
        path.write_text(
            "#!/usr/bin/env python3\n"
            "import sys\n"
            "for raw_command in sys.stdin:\n"
            "    command = raw_command.strip()\n"
            "    if command == 'uci':\n"
            "        print('id name Fake Teacher 1.0', flush=True)\n"
            "        print('option name Hash type spin default 16 min 1 max 65536', flush=True)\n"
            "        print('option name Threads type spin default 1 min 1 max 1', flush=True)\n"
            "        print('option name MultiPV type spin default 1 min 1 max 1', flush=True)\n"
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

    def test_mix_records_deduplicates_and_preserves_source_phase_buckets(self):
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
                (SELFPLAY_SOURCE, "endgame"): 2,
                (1, "opening"): 1,
                (1, "endgame"): 1,
            },
        )

    def test_seeded_openings_are_legal_distinct_and_reproducible(self):
        from training.selfplay import _opening_schedule

        first = _opening_schedule(16, seed=29)
        second = _opening_schedule(16, seed=29)
        self.assertEqual(first, second)
        self.assertEqual(len({row["opening_id"] for row in first}), 16)
        self.assertEqual(len({row["opening_cluster_id"] for row in first}), 16)
        for opening in first:
            board = chess.Board()
            for uci in opening["moves"]:
                move = chess.Move.from_uci(uci)
                self.assertIn(move, board.legal_moves)
                board.push(move)
        self.assertEqual(_opening_schedule(2, seed=29, policy="none"), [
            {"opening_id": "startpos", "opening_cluster_id": selfplay_module._opening_cluster_id(chess.Board()),
             "opening_cluster_root_zobrist": zobrist_key(chess.Board()),
             "opening_cluster_prefix": [], "moves": []},
            {"opening_id": "startpos", "opening_cluster_id": selfplay_module._opening_cluster_id(chess.Board()),
             "opening_cluster_root_zobrist": zobrist_key(chess.Board()),
             "opening_cluster_prefix": [], "moves": []},
        ])

    def test_opening_clusters_follow_replayed_base_position_not_display_name(self):
        from training.selfplay import _OPENING_LINES, _opening_schedule

        scheduled = _opening_schedule(20, seed=29)
        positions = []
        for opening in scheduled:
            board = chess.Board()
            for uci in opening["moves"]:
                move = chess.Move.from_uci(uci)
                self.assertIn(move, board.legal_moves)
                board.push(move)
            positions.append((board.fen(en_passant="fen"), zobrist_key(board)))
            self.assertEqual(len(board.move_stack), len(opening["moves"]))
            name = next(name for name, _ in _OPENING_LINES
                        if opening["opening_id"].startswith(f"{name}-v1-"))
            base_moves = dict(_OPENING_LINES)[name]
            base = chess.Board()
            for uci in base_moves:
                move = chess.Move.from_uci(uci)
                self.assertIn(move, base.legal_moves)
                base.push(move)
            self.assertEqual(opening["opening_cluster_prefix"], list(base_moves))
            self.assertEqual(opening["opening_cluster_root_zobrist"], zobrist_key(base))
            self.assertEqual(opening["opening_cluster_id"],
                             f"opening-root-v1-{zobrist_key(base):016x}")
        self.assertEqual(len({fen for fen, _ in positions}), len(positions))
        self.assertEqual(len({key for _, key in positions}), len(positions))
        self.assertTrue(any(scheduled[index]["opening_cluster_id"] ==
                            scheduled[index + 16]["opening_cluster_id"] for index in range(4)))

    def test_default_mixing_preserves_all_unique_records(self):
        records = []
        key = 0
        for source, phase, count in (
            (SELFPLAY_SOURCE, "middlegame", 5000),
            (1, "endgame", 1),
            (1, "opening", 5),
        ):
            for _ in range(count):
                records.append({"zobrist": key, "source": source, "phase": phase})
                key += 1
        self.assertEqual(len(mix_records(records)), 5006)

    def test_explicit_mixture_cap_keeps_rare_bucket_and_records_audit(self):
        records = ([{"zobrist": key, "source": SELFPLAY_SOURCE, "phase": "middlegame"}
                   for key in range(100)]
                   + [{"zobrist": 1000, "source": 1, "phase": "endgame"}])
        mixed, audit = mix_records_with_audit(records, seed=12, max_per_bucket=8)
        self.assertEqual(len(mixed), 9)
        self.assertEqual([row["zobrist"] for row in mixed if row["source"] == 1], [1000])
        self.assertEqual(audit["seed"], 12)
        self.assertEqual(audit["max_per_bucket"], 8)
        self.assertEqual(audit["discard_reasons"]["bucket_cap"], 92)
        self.assertIn("phase_side_material", audit["before"])
        self.assertIn("target_sign", audit["after"])

    def test_engine_confirms_reported_active_evaluator_and_build(self):
        engine_path = self.make_board_aware_engine()
        with UciEngine(engine_path, timeout=1.0) as engine:
            evidence = engine.confirm_evaluator(None)
        self.assertEqual(evidence["status"], "confirmed")
        self.assertEqual(evidence["evaluator"], "classical")
        self.assertEqual(evidence["build_type"], "Release")
        self.assertEqual(evidence["build_identity"], "b" * 64)

    @unittest.skipUnless(chess is not None, "python-chess is required")
    def test_multi_game_selfplay_records_distinct_openings_and_trajectories(self):
        engine = self.make_board_aware_engine()
        root = Path(self.directory.name)

        first = run_selfplay(
            engine, games=3, depth=1, timeout=2.0, max_plies=4,
            seed=211, min_ply=0, output=root / "one.jsonl",
            pgn=root / "one.pgn", manifest=root / "one.manifest.json",
        )
        second_root = root / "repeat"
        second = run_selfplay(
            engine, games=3, depth=1, timeout=2.0, max_plies=4,
            seed=211, min_ply=0, output=second_root / "positions.jsonl",
            pgn=second_root / "games.pgn", manifest=second_root / "manifest.json",
        )
        self.assertEqual((root / "one.jsonl").read_bytes(),
                         (second_root / "positions.jsonl").read_bytes())
        self.assertEqual([row["trajectory_sha256"] for row in first["games"]],
                         [row["trajectory_sha256"] for row in second["games"]])
        self.assertEqual(len({row["opening_id"] for row in first["games"]}), 3)
        self.assertEqual(len({row["trajectory_sha256"] for row in first["games"]}), 3)
        records = [json.loads(line) for line in (root / "one.jsonl").read_text().splitlines()]
        self.assertEqual(len({record["game_id"] for record in records}), 3)
        self.assertEqual(len({record["root_game_id"] for record in records}), 3)
        self.assertEqual(len({record["opening_cluster_id"] for record in records}), 3)
        self.assert_samples_match_pgn(root / "one.pgn", records)
        for row in first["games"]:
            game_records = [record for record in records if record["game_id"] == row["game_id"]]
            self.assertEqual({record["ply"] for record in game_records},
                             set(range(len(row["opening_prefix"]),
                                       len(row["opening_prefix"]) + 5)))
            self.assertLessEqual(row["plies"] - len(row["opening_prefix"]), 4)
        shard_manifest = json.loads((root / "one.manifest.json").read_text())
        self.assertEqual(shard_manifest["run_record"]["invocation"]["source"], "reconstructed")
        self.assertIn("training/nnue/sample_positions.py",
                      "\n".join(shard_manifest["run_record"]["code"]))

    def test_prefix_initial_sample_obeys_absolute_min_ply_and_sampling_interval(self):
        engine = self.make_board_aware_engine()
        root = Path(self.directory.name)
        payload = run_selfplay(
            engine, games=1, depth=1, timeout=2.0, max_plies=4,
            seed=311, min_ply=5, sample_every=2, output=root / "policy.jsonl",
            pgn=root / "policy.pgn", manifest=root / "policy.manifest.json",
        )
        records = [json.loads(line) for line in (root / "policy.jsonl").read_text().splitlines()]
        game = payload["games"][0]
        prefix_plies = len(game["opening_prefix"])
        self.assertEqual(prefix_plies, 5)
        self.assertEqual([row["ply"] for row in records],
                         list(range(prefix_plies, prefix_plies + 5, 2)))
        self.assert_samples_match_pgn(root / "policy.pgn", records)
        saved = json.loads((root / "policy.manifest.json").read_text())
        self.assertEqual(saved["selfplay"]["configuration"]["max_plies_after_opening_prefix"], 4)

    def test_cli_selfplay_marks_captured_invocation(self):
        engine = self.make_engine("        print('bestmove e2e4', flush=True)\n")
        root = Path(self.directory.name)
        self.assertEqual(selfplay_module.main([
            str(engine), "--games", "1", "--depth", "1", "--timeout", "1",
            "--max-plies", "1", "--min-ply", "0", "--opening-policy", "none",
            "--output", str(root / "cli.jsonl"), "--pgn", str(root / "cli.pgn"),
            "--manifest", str(root / "cli.manifest.json"),
        ]), 0)
        manifest = json.loads((root / "cli.manifest.json").read_text())
        self.assertEqual(manifest["run_record"]["invocation"]["source"], "captured")

    def test_selfplay_output_cannot_alias_engine_or_master_input(self):
        engine = self.make_engine("        print('bestmove e2e4', flush=True)\n")
        with self.assertRaisesRegex(ValueError, "collid|differ"):
            run_selfplay(engine, output=engine, pgn=Path(self.directory.name) / "g.pgn",
                         manifest=Path(self.directory.name) / "m.json")
        master = Path(self.directory.name) / "master.jsonl"
        master.write_text("", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "collid"):
            run_selfplay(engine, output=master, master_positions=master,
                         pgn=Path(self.directory.name) / "g2.pgn",
                         manifest=Path(self.directory.name) / "m2.json")

    def test_selfplay_rejects_unverified_nnue_before_starting_engine(self):
        marker = Path(self.directory.name) / "started.txt"
        engine = self.make_game_engine(["e2e4"], marker)
        network = Path(self.directory.name) / "candidate.nnue"
        network.write_bytes(b"fixture payload")
        with self.assertRaises((OSError, ValueError)):
            run_selfplay(
                engine, nnue_file=network,
                output=Path(self.directory.name) / "out.jsonl",
                pgn=Path(self.directory.name) / "games.pgn",
                manifest=Path(self.directory.name) / "manifest.json",
            )
        self.assertFalse(marker.exists())

    def test_selfplay_output_cannot_alias_verified_nested_candidate_inputs(self):
        engine = self.make_engine("        print('bestmove e2e4', flush=True)\n")
        root = Path(self.directory.name)
        network = root / "candidate.nnue"
        network.write_bytes(b"network")
        manifest_path = network.with_suffix(".manifest.json")
        manifest_path.write_text("{}")
        nested = {}
        for name in ("checkpoint", "dataset_manifest", "config_manifest"):
            path = root / f"{name}.json"
            path.write_text(name)
            nested[name] = {"path": str(path.resolve())}
        verified = {**nested, "network": {"path": str(network.resolve())}}
        with patch.object(selfplay_module, "verify_network_manifest", return_value=verified):
            for index, name in enumerate(("checkpoint", "dataset_manifest", "config_manifest")):
                with self.subTest(name=name), self.assertRaisesRegex(ValueError, "collid"):
                    run_selfplay(
                        engine, nnue_file=network,
                        output=Path(nested[name]["path"]),
                        pgn=root / f"{index}.pgn", manifest=root / f"{index}.manifest.json",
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
            master_positions=master,
            opening_policy="none",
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
        self.assertIsNone(manifest_payload["selfplay"]["configuration"]["nnue_file_sha256"])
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
            opening_policy="none",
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
            opening_policy="none",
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
