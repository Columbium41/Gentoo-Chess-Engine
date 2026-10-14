import gzip
import io
import json
import random
import hashlib
import tempfile
import unittest
from pathlib import Path

import chess

from training.generate_positions import generate_shard, play_game
from training.import_lichess_evals import (
    LICHESS_EVAL_SOURCE,
    convert_line,
    fen_selected,
    import_evals,
    sample_threshold,
)
from training.nnue.manifest import _validated_record, prepare_dataset
from training.selfplay import UciEngine
from training.teacher import MATE_SCORE_CP, TeacherScore, normalise_score


def lichess_line(fen, pvs, depth=30, extra=()):
    evals = [{"pvs": pvs, "knodes": 1000, "depth": depth}, *extra]
    return json.dumps({"fen": fen, "evals": evals}).encode() + b"\n"


BLACK_TO_MOVE = "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq -"
WHITE_TO_MOVE = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -"


class LichessConversionTest(unittest.TestCase):
    def test_white_pov_scores_become_side_to_move(self):
        record, reason = convert_line(
            lichess_line(BLACK_TO_MOVE, [{"cp": 40, "line": "e7e5 g1f3"}]), 16, 0.01)
        self.assertEqual(reason, "kept")
        self.assertEqual(record["teacher_score_cp"], -40)
        self.assertEqual(record["teacher_score"], {"kind": "cp", "value": -40})
        self.assertAlmostEqual(record["target"], normalise_score(-40))
        self.assertEqual(record["teacher_best_move"], "e7e5")
        self.assertEqual(record["source"], LICHESS_EVAL_SOURCE)
        self.assertEqual(record["fen"], BLACK_TO_MOVE + " 0 1")

        record, _ = convert_line(lichess_line(WHITE_TO_MOVE, [{"cp": 40, "line": "e2e4"}]), 16, 0.01)
        self.assertEqual(record["teacher_score_cp"], 40)

    def test_mate_scores_flip_and_saturate(self):
        record, _ = convert_line(lichess_line(BLACK_TO_MOVE, [{"mate": 3, "line": "e7e5"}]), 16, 0.01)
        self.assertEqual(record["teacher_score"], {"kind": "mate", "value": -3})
        self.assertEqual(record["teacher_score_cp"], -MATE_SCORE_CP)
        self.assertEqual(record["target"], -1.0)

    def test_deepest_analysis_is_used(self):
        shallow = {"pvs": [{"cp": 500, "line": "d2d4"}], "knodes": 99999, "depth": 20}
        record, _ = convert_line(
            lichess_line(WHITE_TO_MOVE, [{"cp": 10, "line": "e2e4"}], depth=40, extra=[shallow]),
            16, 0.01)
        self.assertEqual((record["teacher_score_cp"], record["teacher_depth"]), (10, 40))

    def test_rejections(self):
        line = lichess_line(WHITE_TO_MOVE, [{"cp": 10, "line": "e2e4"}], depth=10)
        self.assertEqual(convert_line(line, 16, 0.01), (None, "shallow"))
        line = lichess_line(WHITE_TO_MOVE, [{"cp": 10, "line": "e2e5"}])
        self.assertEqual(convert_line(line, 16, 0.01), (None, "illegal_pv"))
        mated = "7k/6Q1/6K1/8/8/8/8/8 b - -"
        self.assertEqual(convert_line(lichess_line(mated, [{"mate": -1, "line": ""}]), 16, 0.01),
                         (None, "terminal"))
        self.assertEqual(convert_line(b"{not json\n", 16, 0.01), (None, "malformed"))

    def test_sampling_is_seeded_and_close_to_rate(self):
        threshold = sample_threshold(0.25)
        fens = [f"fen-{index}".encode() for index in range(20000)]
        kept = [fen for fen in fens if fen_selected(fen, 7, threshold)]
        self.assertEqual(kept, [fen for fen in fens if fen_selected(fen, 7, threshold)])
        self.assertNotEqual(kept, [fen for fen in fens if fen_selected(fen, 8, threshold)])
        self.assertAlmostEqual(len(kept) / len(fens), 0.25, delta=0.02)
        self.assertTrue(all(fen_selected(fen, 7, sample_threshold(1.0)) for fen in fens[:100]))


class LichessImportTest(unittest.TestCase):
    def write_source(self, directory):
        board = chess.Board()
        lines = []
        for move in ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6", "b5a4", "g8f6"]:
            fen = " ".join(board.fen().split()[:4])
            lines.append(lichess_line(fen, [{"cp": 25, "line": move}], depth=25))
            board.push_uci(move)
        lines.append(lines[0])  # duplicate position
        lines.append(lichess_line(WHITE_TO_MOVE, [{"cp": 1, "line": "e2e4"}], depth=3))
        source = Path(directory) / "evals.jsonl"
        source.write_bytes(b"".join(lines))
        return source

    def test_import_writes_handoff_ready_deduplicated_shards(self):
        with tempfile.TemporaryDirectory() as directory:
            source = self.write_source(directory)
            output = Path(directory) / "out"
            summary = import_evals(str(source), output, sample_rate=1.0, seed=0,
                                   shard_size=5, min_depth=16, workers=2,
                                   progress=io.StringIO())
            self.assertTrue(summary["complete_input_read"])
            self.assertEqual(summary["record_count"], 8)
            self.assertEqual(summary["counts"]["duplicate"], 1)
            self.assertEqual(summary["counts"]["shallow"], 1)
            self.assertEqual([shard["record_count"] for shard in summary["shards"]], [5, 3])

            first = (output / "lichess-00000.jsonl.gz").read_bytes()
            again = Path(directory) / "again"
            import_evals(str(source), again, sample_rate=1.0, seed=0, shard_size=5,
                         min_depth=16, workers=1, progress=io.StringIO())
            self.assertEqual(first, (again / "lichess-00000.jsonl.gz").read_bytes())

            handoff = prepare_dataset(
                output / "lichess-00000.jsonl.gz", output / "lichess-00000.manifest.json",
                Path(directory) / "train.nnd", Path(directory) / "validation.nnd",
                Path(directory) / "dataset.json", validation_fraction=0.4, seed=0)
            self.assertEqual(handoff["teacher_labels"]["verified"], 5)

    def test_resume_continues_after_last_complete_shard(self):
        with tempfile.TemporaryDirectory() as directory:
            source = self.write_source(directory)
            output = Path(directory) / "out"
            options = dict(sample_rate=1.0, seed=0, shard_size=3, min_depth=16, workers=2,
                           progress=io.StringIO())
            import_evals(str(source), output, **options)
            original = {path.name: path.read_bytes() for path in output.glob("lichess-0000*")}
            for path in output.glob("lichess-00002*"):
                path.unlink()

            summary = import_evals(str(source), output, resume=True, **options)
            self.assertEqual(summary["resumed_from_shards"], 2)
            self.assertEqual(summary["record_count"], 8)
            self.assertEqual([shard["record_count"] for shard in summary["shards"]], [3, 3, 2])
            self.assertGreater(summary["counts"]["resume_skipped_lines"], 0)
            self.assertEqual({path.name: path.read_bytes()
                              for path in output.glob("lichess-0000*")}, original)

            (output / "lichess-00003.jsonl.gz").write_bytes(b"partial")
            with self.assertRaisesRegex(ValueError, "incomplete"):
                import_evals(str(source), output, resume=True, **options)
            (output / "lichess-00003.jsonl.gz").unlink()
            with self.assertRaisesRegex(ValueError, "import configuration"):
                import_evals(str(source), output, resume=True, **dict(options, min_depth=20))
            with self.assertRaisesRegex(ValueError, "nothing to resume"):
                import_evals(str(source), Path(directory) / "empty", resume=True, **options)

    def test_handoff_rejects_depth_below_external_minimum(self):
        with tempfile.TemporaryDirectory() as directory:
            source = self.write_source(directory)
            output = Path(directory) / "out"
            import_evals(str(source), output, sample_rate=1.0, seed=0, shard_size=100,
                         min_depth=16, workers=1, progress=io.StringIO())
            manifest = json.loads((output / "lichess-00000.manifest.json").read_text())
            with gzip.open(output / "lichess-00000.jsonl.gz") as handle:
                record = json.loads(handle.readline())
            _validated_record(record, 1, 0.01, manifest)
            record["teacher_depth"] = 15
            with self.assertRaisesRegex(ValueError, "below label contract"):
                _validated_record(record, 1, 0.01, manifest)


class FakeEngine:
    def new_game(self):
        pass

    def search(self, position, depth=None, *, nodes=None):
        board = chess.Board()
        tokens = position.split()
        for move in tokens[2:] if len(tokens) > 2 else []:
            board.push_uci(move)
        return sorted(move.uci() for move in board.legal_moves)[0]

    def identity(self):
        return {"name": "fake engine", "stderr_tail": ""}


class FakeTeacher:
    """Scores White as `white_cp` ahead in every position."""

    def __init__(self, white_cp):
        self.white_cp = white_cp

    def score(self, fen, depth):
        board = chess.Board(fen)
        cp = self.white_cp if board.turn == chess.WHITE else -self.white_cp
        best = sorted(move.uci() for move in board.legal_moves)[0]
        return TeacherScore(cp, normalise_score(cp), depth, "cp", cp, best)

    def identity(self):
        return {"name": "fake teacher", "author": "test", "path": "fake", "resolved_path": None,
                "sha256": None, "supported_options": [],
                "effective_options": {"Hash": 16, "Threads": 1, "MultiPV": 1}}


CONFIG = {
    "seed": 3, "games_per_shard": 2, "engine_nodes": 100, "engine_hash_mb": 16,
    "random_plies": [2, 4], "max_plies": 60,
    "adjudication": {"win_cp": 1000, "win_plies": 4, "draw_cp": 10, "draw_plies": 6,
                     "draw_min_ply": 10},
    "teacher_depth": 9, "teacher_hash_mb": 16, "teacher_timeout_seconds": 5.0,
    "output_scale": 100.0,
}


class GeneratePositionsTest(unittest.TestCase):
    def test_win_adjudication_sets_side_to_move_results(self):
        records, result = play_game(FakeEngine(), FakeTeacher(1200), random.Random(1), "g", CONFIG)
        self.assertEqual(result, "1-0")
        self.assertEqual(len(records), 4)
        for record in records:
            white = record["fen"].split()[1] == "w"
            self.assertEqual(record["result_stm"], 1 if white else -1)
            self.assertEqual(record["game_result"], "1-0")
        self.assertTrue(all("engine_move" in record for record in records[:-1]))
        self.assertNotIn("engine_move", records[-1])

    def test_draw_adjudication_waits_for_minimum_ply(self):
        records, result = play_game(FakeEngine(), FakeTeacher(0), random.Random(1), "g", CONFIG)
        self.assertEqual(result, "1/2-1/2")
        self.assertTrue(all(record["result_stm"] == 0 for record in records))
        self.assertGreaterEqual(records[-1]["ply"], 10)

    def test_unfinished_games_have_no_result(self):
        config = dict(CONFIG, max_plies=8)
        records, result = play_game(FakeEngine(), FakeTeacher(300), random.Random(1), "g", config)
        self.assertIsNone(result)
        self.assertTrue(all(record["result_stm"] is None for record in records))

    def test_shards_are_reproducible_and_pass_handoff(self):
        from training.generate_positions import _provenance

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            provenance = _provenance(CONFIG)
            outputs = []
            for name in ("a", "b"):
                generate_shard(FakeEngine(), FakeTeacher(1200), 5, root / name, CONFIG, provenance)
                outputs.append((root / name / "selfplay-00005.jsonl.gz").read_bytes())
            self.assertEqual(outputs[0], outputs[1])
            handoff = prepare_dataset(
                root / "a" / "selfplay-00005.jsonl.gz", root / "a" / "selfplay-00005.manifest.json",
                root / "train.nnd", root / "validation.nnd", root / "dataset.json",
                validation_fraction=0.5, seed=0)
            self.assertGreater(handoff["teacher_labels"]["verified"], 0)
            self.assertEqual(handoff["teacher_labels"]["legacy_unverified"], 0)

    def test_engine_nnue_file_option_is_recorded_and_optional(self):
        from unittest import mock

        from training import generate_positions as gp

        def args(*extra):
            return gp.build_parser().parse_args(
                ["--engine", "e", "--teacher", "t", "--output-dir", "o", "--shards", "1", *extra])

        self.assertNotIn("engine_nnue", gp._config_from_args(args()))
        with tempfile.TemporaryDirectory() as directory:
            network = Path(directory) / "net.nnue"
            network.write_bytes(b"network")
            config = gp._config_from_args(args("--engine-nnue-file", str(network)))
            recorded = config["engine_nnue"]
            self.assertEqual(recorded["path"], str(network.resolve()))
            self.assertEqual(recorded["sha256"], hashlib.sha256(b"network").hexdigest())
            self.assertEqual(gp._provenance(config)["generation_config"]["engine_nnue"], recorded)
            with mock.patch.object(gp, "UciEngine") as engine_class, \
                    mock.patch.object(gp, "UciTeacher"):
                gp._worker_start("e", "t", config)
                engine = engine_class.return_value
                engine.configure.assert_called_once_with(
                    {"Hash": 16, "Threads": 1, "OwnBook": False, "NNUEFile": str(network.resolve())})
                engine.confirm_evaluator.assert_called_once_with(network.resolve())
                gp._worker_start("e", "t", gp._config_from_args(args()))
                self.assertNotIn("NNUEFile", engine.configure.call_args.args[0])
                engine.confirm_evaluator.assert_called_with(None)
        with self.assertRaisesRegex(ValueError, "not found"):
            gp._config_from_args(args("--engine-nnue-file", "/nonexistent/net.nnue"))


class EngineSearchLimitTest(unittest.TestCase):
    def test_exactly_one_limit_is_required(self):
        engine = UciEngine("unused")
        with self.assertRaisesRegex(ValueError, "exactly one"):
            engine.search("startpos")
        with self.assertRaisesRegex(ValueError, "exactly one"):
            engine.search("startpos", 3, nodes=100)


if __name__ == "__main__":
    unittest.main()
