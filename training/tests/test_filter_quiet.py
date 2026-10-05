import gzip
import json
import tempfile
import unittest
from pathlib import Path

from training.filter_quiet import drop_reason, filter_shard
from training.generate_positions import _provenance, generate_shard
from training.nnue.dataset import read_dataset
from training.nnue.manifest import prepare_dataset
from training.position_shards import write_shard
from training.tests.test_position_data import CONFIG, FakeEngine, FakeTeacher


def record(fen, best):
    return {"fen": fen, "teacher_best_move": best}


def read_records(path):
    with gzip.open(path, "rb") as handle:
        return [json.loads(line) for line in handle]


class DropReasonTest(unittest.TestCase):
    def test_reasons(self):
        start = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
        self.assertIsNone(drop_reason(record(start, "e2e4")))
        self.assertEqual(drop_reason(record(start, None)), "no_best_move")
        capture = "rnbqkbnr/ppp1pppp/8/3p4/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2"
        self.assertEqual(drop_reason(record(capture, "e4d5")), "capture_best_move")
        self.assertIsNone(drop_reason(record(capture, "e4e5")))
        en_passant = "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3"
        self.assertEqual(drop_reason(record(en_passant, "e5f6")), "capture_best_move")
        check = "rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3"
        self.assertEqual(drop_reason(record(check, "e1f2")), "in_check")

    def test_missing_or_illegal_best_move_is_rejected(self):
        start = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
        with self.assertRaisesRegex(ValueError, "requires the teacher_best_move"):
            drop_reason({"fen": start})
        with self.assertRaisesRegex(ValueError, "illegal"):
            drop_reason(record(start, "e2e5"))


class ShardFixture(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)
        generate_shard(FakeEngine(), FakeTeacher(1200), 0, self.root / "in", CONFIG,
                       _provenance(CONFIG))
        self.data = self.root / "in" / "selfplay-00000.jsonl.gz"
        self.manifest = self.root / "in" / "selfplay-00000.manifest.json"

    def tearDown(self):
        self.directory.cleanup()


class ShardTest(ShardFixture):
    def setUp(self):
        super().setUp()
        # The fake games contain no captures or checks; make one record droppable.
        records = read_records(self.data)
        records[1]["teacher_best_move"] = None
        write_shard(records, self.data, self.manifest, json.loads(self.manifest.read_text()))

    def test_filtered_shard_is_quiet_and_passes_handoff(self):
        out_data = self.root / "out" / self.data.name
        out_manifest = self.root / "out" / self.manifest.name
        block = filter_shard(self.data, self.manifest, out_data, out_manifest)
        source = read_records(self.data)
        kept = read_records(out_data)
        self.assertEqual(block["input_record_count"], len(source))
        self.assertEqual(block["kept"], len(kept))
        self.assertEqual(block["kept"] + sum(block["dropped"].values()), len(source))
        self.assertEqual(block["dropped"]["no_best_move"], 1)
        self.assertTrue(all(drop_reason(item) is None for item in kept))
        self.assertEqual(kept, [item for item in source if drop_reason(item) is None])
        manifest = json.loads(out_manifest.read_text())
        self.assertEqual(manifest["quiet_filter"], block)
        self.assertEqual(manifest["record_count"], len(kept))

        handoff = prepare_dataset(out_data, out_manifest, self.root / "t.nnd",
                                  self.root / "v.nnd", self.root / "d.json",
                                  validation_fraction=0.5, seed=0)
        self.assertEqual(handoff["record_count"], len(kept))

        again = self.root / "again"
        filter_shard(self.data, self.manifest, again / out_data.name, again / out_manifest.name)
        self.assertEqual((again / out_data.name).read_bytes(), out_data.read_bytes())

    def test_checksum_mismatch_is_rejected(self):
        manifest = json.loads(self.manifest.read_text())
        manifest["output_sha256"] = "0" * 64
        self.manifest.write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "checksum"):
            filter_shard(self.data, self.manifest, self.root / "o.jsonl.gz", self.root / "o.json")


class ResultBlendTest(ShardFixture):
    def handoff(self, name, **kwargs):
        directory = self.root / name
        payload = prepare_dataset(self.data, self.manifest, directory / "t.nnd",
                                  directory / "v.nnd", directory / "d.json",
                                  validation_fraction=0.5, seed=0, **kwargs)
        return directory, payload

    def test_train_targets_blend_with_result_and_validation_is_unchanged(self):
        plain_dir, plain = self.handoff("plain")
        blend_dir, blend = self.handoff("blend", result_weight=0.25)
        self.assertNotIn("result_blend", plain)
        self.assertNotIn("result_blend", plain["config"])
        self.assertEqual(blend["result_blend"]["weight"], 0.25)
        self.assertEqual((plain_dir / "v.nnd").read_bytes(), (blend_dir / "v.nnd").read_bytes())

        source = {item["zobrist"]: item for item in read_records(self.data)}
        train = list(read_dataset(blend_dir / "t.nnd"))
        for row in train:
            item = source[row.zobrist]
            self.assertIsNotNone(item["result_stm"])
            expected = 0.75 * item["target"] + 0.25 * item["result_stm"]
            self.assertAlmostEqual(row.target, expected, places=6)
        self.assertEqual(blend["result_blend"]["train_blended"], len(train))
        self.assertEqual(blend["result_blend"]["train_teacher_only"], 0)

        _, zero = self.handoff("zero", result_weight=0.0)
        self.assertEqual(zero["config_sha256"], plain["config_sha256"])

    def test_records_without_result_keep_teacher_target(self):
        records = read_records(self.data)
        for item in records:
            item["result_stm"] = None
        manifest = json.loads(self.manifest.read_text())
        write_shard(records, self.data, self.manifest, manifest)
        directory, payload = self.handoff("none", result_weight=0.5)
        source = {item["zobrist"]: item for item in records}
        for row in read_dataset(directory / "t.nnd"):
            self.assertAlmostEqual(row.target, source[row.zobrist]["target"], places=6)
        self.assertEqual(payload["result_blend"]["train_blended"], 0)

    def test_invalid_weight_is_rejected(self):
        for weight in (-0.1, 1.5):
            with self.assertRaisesRegex(ValueError, "result_weight"):
                self.handoff(f"bad{weight}", result_weight=weight)


if __name__ == "__main__":
    unittest.main()
