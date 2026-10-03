import hashlib
import json
import subprocess
import sys
import tempfile
import unittest

from training.nnue.sample_positions import PLY_CONVENTION, SAMPLE_POLICY_VERSION
from pathlib import Path

from training.import_pgn import PgnImportError, load_games
from training.nnue.sample_positions import (
    MASTER_GAME_SOURCE,
    sample_master_games,
    sample_positions,
)


ROOT = Path(__file__).parents[2]
FIXTURE = ROOT / "training/tests/fixtures/sample_games.pgn"


class ImportPgnTest(unittest.TestCase):
    def test_load_games_preserves_ids_and_rejects_no_invalid_moves(self):
        games = load_games(FIXTURE)

        self.assertEqual([game.game_id for game in games], ["fixture-1", "fixture-endgame"])
        self.assertGreaterEqual(len(games[0].moves), 20)
        self.assertGreater(len(games[1].moves), 8)
        self.assertEqual(games[0].headers["White"], "Fixture White")
        self.assertEqual(games[1].headers["SetUp"], "1")

    def test_sampling_retains_fen_game_id_source_and_both_later_phases(self):
        records = sample_positions(FIXTURE, min_ply=4, seed=7)

        self.assertTrue(records)
        self.assertTrue(all(record.ply >= 4 for record in records))
        self.assertTrue(all(len(record.fen.split()) == 6 for record in records))
        self.assertTrue(all(record.source == MASTER_GAME_SOURCE for record in records))
        self.assertEqual(len({record.zobrist for record in records}), len(records))
        self.assertEqual(
            {record.game_id for record in records},
            {"fixture-1", "fixture-endgame"},
        )
        phases = {record.phase for record in records}
        self.assertTrue({"middlegame", "endgame"} <= phases)

    def test_sampling_same_seed_reproduces_record_order(self):
        first = sample_positions(
            FIXTURE,
            min_ply=4,
            sample_every=2,
            sample_rate=0.65,
            seed=19,
        )
        second = sample_positions(
            FIXTURE,
            min_ply=4,
            sample_every=2,
            sample_rate=0.65,
            seed=19,
        )

        self.assertEqual(first, second)

    def test_zero_minimum_ply_includes_the_initial_position(self):
        records = sample_positions(FIXTURE, min_ply=0, sample_every=4)

        self.assertEqual(records[0].game_id, "fixture-1")
        self.assertEqual(records[0].ply, 0)
        self.assertEqual(records[0].fen, "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1")

    def test_sampling_deduplicates_positions_by_position_key(self):
        duplicate_game = """
[Event "Duplicate"]
[GameId "duplicate-a"]
[Result "*"]

1. e4 e5 2. Nf3 Nc6 *

[Event "Duplicate"]
[GameId "duplicate-b"]
[Result "*"]

1. e4 e5 2. Nf3 Nc6 *
"""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "duplicates.pgn"
            path.write_text(duplicate_game, encoding="utf-8")

            records = sample_positions(path, min_ply=1)

        self.assertEqual(len(records), 4)
        self.assertEqual({record.game_id for record in records}, {"duplicate-a"})

    def test_manifest_records_input_checksum_policy_parser_and_count(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "positions.jsonl"
            manifest = Path(directory) / "positions.manifest.json"
            records = sample_master_games(
                FIXTURE,
                output=output,
                manifest=manifest,
                min_ply=4,
                sample_every=2,
                sample_rate=1.0,
                seed=23,
            )

            payload = json.loads(manifest.read_text(encoding="utf-8"))
            output_records = [
                json.loads(line)
                for line in output.read_text(encoding="utf-8").splitlines()
            ]

        self.assertEqual(payload["input_path"], str(FIXTURE))
        self.assertEqual(
            payload["input_sha256"],
            hashlib.sha256(FIXTURE.read_bytes()).hexdigest(),
        )
        self.assertEqual(payload["parser_version"], "1")
        self.assertEqual(payload["record_count"], len(records))
        self.assertEqual(payload["sample_policy"], {
            "deduplicate": True,
            "min_ply": 4,
            "sample_every": 2,
            "sample_rate": 1.0,
            "seed": 23,
            "version": SAMPLE_POLICY_VERSION,
            "ply_convention": PLY_CONVENTION,
        })
        self.assertEqual(len(output_records), len(records))
        self.assertEqual(output_records[0]["fen"], records[0].fen)
        self.assertEqual(output_records[0]["game_id"], records[0].game_id)

    def test_command_line_import_writes_positions_and_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "positions.jsonl"
            manifest = root / "positions.manifest.json"
            result = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "training/import_pgn.py"),
                    str(FIXTURE),
                    "--output",
                    str(output),
                    "--manifest",
                    str(manifest),
                ],
                cwd=ROOT,
                check=False,
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue(output.exists())
            self.assertTrue(manifest.exists())

    def test_rejects_variants_and_illegal_movetext(self):
        cases = {
            "variant": """
[Event "Variant"]
[Variant "Chess960"]
[Result "*"]

1. e4 *
""",
            "illegal": """
[Event "Illegal"]
[GameId "illegal"]
[Result "*"]

1. e4 e5 2. e5 *
""",
        }
        with tempfile.TemporaryDirectory() as directory:
            for name, text in cases.items():
                with self.subTest(name=name):
                    path = Path(directory) / f"{name}.pgn"
                    path.write_text(text, encoding="utf-8")
                    with self.assertRaises(PgnImportError):
                        load_games(path)


if __name__ == "__main__":
    unittest.main()
