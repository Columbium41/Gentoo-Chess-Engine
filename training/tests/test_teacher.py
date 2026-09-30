import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from training.label_with_teacher import label_positions
from training.teacher import (
    TeacherProtocolError,
    TeacherTimeout,
    TeacherUnavailable,
    UciTeacher,
    label_position,
)


START_FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
ROOT = Path(__file__).parents[2]


class TeacherTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()

    def tearDown(self):
        self.directory.cleanup()

    def make_engine(self, body: str) -> Path:
        path = Path(self.directory.name) / "fake-teacher.py"
        path.write_text(
            "#!/usr/bin/env python3\n"
            "import sys\n"
            "for command in sys.stdin:\n"
            "    command = command.strip()\n"
            "    if command == 'uci':\n"
            "        print('id name Fake Teacher 1.0', flush=True)\n"
            "        print('id author test', flush=True)\n"
            "        print('uciok', flush=True)\n"
            "    elif command == 'isready':\n"
            "        print('readyok', flush=True)\n"
            "    elif command.startswith('go depth '):\n"
            + body
            + "        print('bestmove e2e4', flush=True)\n"
            "    elif command == 'quit':\n"
            "        break\n",
            encoding="utf-8",
        )
        path.chmod(0o755)
        return path

    def test_label_position_normalises_cp_without_flipping_fen_side(self):
        engine = self.make_engine(
            "        print('info depth 6 score cp 400', flush=True)\n"
        )
        target = label_position(
            str(engine),
            "8/8/8/8/8/8/8/K1k5 b - - 0 1",
            6,
        )
        self.assertAlmostEqual(target, 2.0 / (1.0 + math.exp(-1.0)) - 1.0)

    def test_mate_scores_clamp_to_the_target_interval(self):
        engine = self.make_engine(
            "        print('info depth 4 score mate -2', flush=True)\n"
        )
        self.assertEqual(label_position(str(engine), START_FEN, 4), -1.0)

    def test_mate_zero_labels_checkmated_side_to_move_as_losing(self):
        engine = self.make_engine(
            "        print('info depth 0 score mate 0', flush=True)\n"
        )
        with UciTeacher(engine, timeout=1.0) as teacher:
            result = teacher.score(START_FEN, 8)
        self.assertEqual(result.score_cp, -30000)
        self.assertEqual(result.target, -1.0)
        self.assertEqual((result.kind, result.value), ("mate", 0))

    def test_mate_negative_zero_labels_checkmated_side_to_move_as_losing(self):
        engine = self.make_engine(
            "        print('info depth 0 score mate -0', flush=True)\n"
        )
        with UciTeacher(engine, timeout=1.0) as teacher:
            result = teacher.score(START_FEN, 8)
        self.assertEqual(result.score_cp, -30000)
        self.assertEqual(result.target, -1.0)
        self.assertEqual((result.kind, result.value), ("mate", 0))

    def test_cp_zero_remains_a_draw(self):
        engine = self.make_engine(
            "        print('info depth 5 score cp 0', flush=True)\n"
        )
        with UciTeacher(engine, timeout=1.0) as teacher:
            result = teacher.score(START_FEN, 5)
        self.assertEqual(result.score_cp, 0)
        self.assertEqual(result.target, 0.0)
        self.assertEqual((result.kind, result.value), ("cp", 0))

    def test_positive_mate_remains_winning(self):
        engine = self.make_engine(
            "        print('info depth 4 score mate 2', flush=True)\n"
        )
        with UciTeacher(engine, timeout=1.0) as teacher:
            result = teacher.score(START_FEN, 4)
        self.assertEqual(result.score_cp, 30000)
        self.assertEqual(result.target, 1.0)
        self.assertEqual((result.kind, result.value), ("mate", 2))

    def test_teacher_returns_raw_score_and_observed_depth(self):
        engine = self.make_engine(
            "        print('info depth 3 score cp -50', flush=True)\n"
        )
        with UciTeacher(engine, timeout=1.0) as teacher:
            result = teacher.score(START_FEN, 3)
        self.assertEqual(result.score_cp, -50)
        self.assertAlmostEqual(
            result.target, 2.0 / (1.0 + math.exp(50.0 / 400.0)) - 1.0
        )
        self.assertEqual(result.depth, 3)
        self.assertEqual(result.kind, "cp")
        self.assertEqual(result.value, -50)

    def test_missing_engine_is_explicit(self):
        with self.assertRaises(TeacherUnavailable):
            label_position("/missing/fake-teacher", START_FEN, 2)

    def test_bestmove_without_score_is_malformed(self):
        engine = self.make_engine(
            "        print('info depth 2 nodes 3', flush=True)\n"
        )
        with self.assertRaises(TeacherProtocolError):
            label_position(str(engine), START_FEN, 2)

    def test_engine_that_never_answers_times_out(self):
        engine = self.make_engine("        import time; time.sleep(2.0)\n")
        with self.assertRaises(TeacherTimeout):
            with UciTeacher(engine, timeout=0.2) as teacher:
                teacher.score(START_FEN, 2)

    def test_partial_output_cannot_bypass_teacher_timeout(self):
        engine = self.make_engine(
            "        import os, time\n"
            "        sys.stdout.write('info depth 2 score cp 0')\n"
            "        sys.stdout.flush()\n"
            "        time.sleep(0.2)\n"
            "        os._exit(0)\n"
        )
        with self.assertRaises(TeacherTimeout):
            with UciTeacher(engine, timeout=0.05) as teacher:
                teacher.score(START_FEN, 2)

    def test_context_manager_sends_quit_and_reaps_child(self):
        engine = self.make_engine(
            "        print('info depth 2 score cp 0', flush=True)\n"
        )
        with UciTeacher(engine, timeout=1.0) as teacher:
            teacher.score(START_FEN, 2)
        self.assertIsNotNone(teacher.process)
        self.assertIsNotNone(teacher.process.poll())

    def test_label_positions_writes_records_and_score_contract_manifest(self):
        engine = self.make_engine(
            "        print('info depth 5 score cp 200', flush=True)\n"
        )
        input_path = Path(self.directory.name) / "positions.jsonl"
        output_path = Path(self.directory.name) / "labels.jsonl"
        manifest_path = Path(self.directory.name) / "labels.manifest.json"
        input_path.write_text(
            json.dumps({"game_id": "g1", "fen": START_FEN, "ply": 12}) + "\n",
            encoding="utf-8",
        )

        count = label_positions(
            input_path,
            output_path,
            manifest_path,
            str(engine),
            depth=5,
            timeout=1.0,
            output_scale=100.0,
        )

        self.assertEqual(count, 1)
        record = json.loads(output_path.read_text(encoding="utf-8"))
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(record["game_id"], "g1")
        self.assertEqual(record["teacher_score_cp"], 200)
        self.assertEqual(record["teacher_depth"], 5)
        self.assertAlmostEqual(record["target_scale"], 0.01)
        self.assertEqual(manifest["record_count"], 1)
        self.assertEqual(manifest["label_config"]["target_scale"], 0.01)
        self.assertEqual(
            manifest["score_contract"]["perspective"], "side_to_move"
        )
        self.assertEqual(
            manifest["teacher"]["identity"]["name"], "Fake Teacher 1.0"
        )

    def test_failed_batch_does_not_publish_partial_artifacts(self):
        engine = self.make_engine(
            "        print('info depth 5 nodes 1', flush=True)\n"
        )
        input_path = Path(self.directory.name) / "positions.jsonl"
        output_path = Path(self.directory.name) / "labels.jsonl"
        manifest_path = Path(self.directory.name) / "labels.manifest.json"
        input_path.write_text(
            json.dumps({"fen": START_FEN}) + "\n", encoding="utf-8"
        )

        with self.assertRaises(TeacherProtocolError):
            label_positions(
                input_path,
                output_path,
                manifest_path,
                str(engine),
                depth=5,
                timeout=1.0,
            )

        self.assertFalse(output_path.exists())
        self.assertFalse(manifest_path.exists())

    def test_command_line_labels_positions_and_reports_count(self):
        engine = self.make_engine(
            "        print('info depth 5 score cp 200', flush=True)\n"
        )
        input_path = Path(self.directory.name) / "positions.jsonl"
        output_path = Path(self.directory.name) / "labels.jsonl"
        manifest_path = Path(self.directory.name) / "labels.manifest.json"
        input_path.write_text(
            json.dumps({"fen": START_FEN}) + "\n", encoding="utf-8"
        )

        result = subprocess.run(
            [
                sys.executable,
                str(ROOT / "training/label_with_teacher.py"),
                str(input_path),
                "--engine",
                str(engine),
                "--output",
                str(output_path),
                "--manifest",
                str(manifest_path),
                "--depth",
                "5",
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )

        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("labeled 1 positions", result.stdout)
        self.assertTrue(output_path.exists())
        self.assertTrue(manifest_path.exists())


if __name__ == "__main__":
    unittest.main()
