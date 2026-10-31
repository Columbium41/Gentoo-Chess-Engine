"""Compact packed datasets: encoding, conversion, training identity, import, parity."""

import json
import random
import shutil
import tempfile
import unittest
from pathlib import Path

import chess
import numpy as np
import torch

from training.import_binpack import default_converter, import_binpack
from training.nnue.compact import (MAX_PIECES, ROW_BYTES, TARGET_QUANTUM, chunked_epoch_plan,
                                   convert_packed, plan_row_ids, shuffle_bucket_order,
                                   shuffle_buckets_of,
                                   decode_boards, decode_rows, dequantize_target, encode_rows,
                                   quantize_target, validate_rows)
from training.nnue.features_v3 import halfka_bags
from training.nnue.packed import NO_RESULT, PackedDataset, halfkp_bags, publish_packed
from training.nnue.parity_v3 import dataset_sample
from training.nnue.sample_positions import zobrist_key
from training.nnue.train_packed import RowReader, train_packed
from training.teacher import score_contract
from training.tests.test_import_binpack import EN_PASSANT, OPENING, chain, chunk, move16

CONVERTER = default_converter()


def board_codes(board):
    codes = np.zeros(64, dtype=np.uint8)
    for square, piece in board.piece_map().items():
        codes[square] = piece.piece_type + (0 if piece.color else 6)
    return codes


def random_positions(count, seed):
    """Positions from seeded random games (all piece counts from 32 down)."""
    rng = random.Random(seed)
    positions = []
    while len(positions) < count:
        board = chess.Board()
        for _ in range(rng.randrange(0, 160)):
            moves = list(board.legal_moves)
            if not moves:
                break
            board.push(rng.choice(moves))
        positions.append(board)
    return positions


def columns_for(positions, seed):
    rng = np.random.default_rng(seed)
    count = len(positions)
    return {
        "board": np.stack([board_codes(board) for board in positions]),
        "side_to_move": np.array([1 if board.turn else 0 for board in positions], np.uint8),
        # On the 1/32767 grid, so the compact form is lossless.
        "target": dequantize_target(rng.integers(-TARGET_QUANTUM, TARGET_QUANTUM + 1, count)),
        "result": rng.choice(np.array([-1, 0, 1, NO_RESULT], np.int8), count),
        "source": rng.choice(np.array([2, 4, 5], np.uint8), count),
        "phase": rng.integers(0, 3, count).astype(np.uint8),
        "zobrist": np.array([zobrist_key(board) for board in positions], np.uint64),
    }


def write_v1_dataset(directory: Path, columns, validation):
    """A version-1 packed dataset from in-memory columns (publish_packed)."""
    staging = directory.with_name(f".{directory.name}.staging")
    staging.mkdir(parents=True)
    for name, values in columns.items():
        np.save(staging / f"{name}.npy", values)
    config = {"feature_layout_id": 1, "seed": 0, "validation_fraction": 0.25,
              "group_key": "synthetic", "split_rule": "random", "dedupe": "none"}
    return publish_packed(staging, directory, validation, contract=score_contract(0.01),
                          config=config, shards=[], input_rows=len(validation))


class EncodingTest(unittest.TestCase):
    def test_round_trip_and_target_precision(self):
        positions = random_positions(300, seed=1)
        columns = columns_for(positions, seed=2)
        raw = encode_rows(columns["board"], columns["side_to_move"], columns["target"],
                          columns["result"], columns["source"], columns["phase"])
        self.assertEqual(raw.shape, (300, ROW_BYTES))
        validate_rows(raw)
        decoded = decode_rows(raw)
        for name in ("board", "side_to_move", "target", "result", "source", "phase"):
            np.testing.assert_array_equal(decoded[name], columns[name], name)
            self.assertEqual(decoded[name].dtype, np.asarray(columns[name]).dtype, name)
        # Off-grid targets: error at most half a step (1/65534).
        dense = np.linspace(-1, 1, 2_000_001, dtype=np.float32)
        error = np.abs(dequantize_target(quantize_target(dense)).astype(np.float64)
                       - dense.astype(np.float64))
        self.assertLessEqual(error.max(), 0.5 / TARGET_QUANTUM + 1e-7)
        self.assertGreater(error.max(), 0.45 / TARGET_QUANTUM)
        # Half away from zero, symmetric, and never -32768.
        ties = np.array([0.5, -0.5, 1.5, -1.5]) / TARGET_QUANTUM
        np.testing.assert_array_equal(quantize_target(ties.astype(np.float32)),
                                      quantize_target(-ties.astype(np.float32)) * -1)
        self.assertEqual(int(quantize_target(np.float32(-1.0))), -TARGET_QUANTUM)
        with self.assertRaisesRegex(ValueError, "in \\[-1, 1\\]"):
            quantize_target(np.float32(1.0001))
        with self.assertRaisesRegex(ValueError, "finite"):
            quantize_target(np.float32("nan"))

    def test_feature_bags_match_uncompressed(self):
        positions = random_positions(200, seed=3)
        columns = columns_for(positions, seed=4)
        raw = encode_rows(columns["board"], columns["side_to_move"], columns["target"],
                          columns["result"], columns["source"], columns["phase"])
        boards = decode_boards(raw)
        for bags in (halfka_bags, halfkp_bags):
            for left, right in zip(bags(columns["board"]), bags(boards)):
                np.testing.assert_array_equal(left, right)

    def test_more_than_32_pieces_is_rejected(self):
        board = board_codes(chess.Board())[None, :].copy()
        board[0, 16:24] = 1  # 8 extra white pawns on rank 3: 40 pieces
        args = (np.ones(1), np.zeros(1), np.zeros(1), np.zeros(1), np.zeros(1))
        with self.assertRaisesRegex(ValueError, "more than 32 pieces"):
            encode_rows(board, *args)
        board[0, 16:24] = 0
        board[0, 16] = 1  # 33 pieces
        with self.assertRaisesRegex(ValueError, "more than 32 pieces"):
            encode_rows(board, *args)
        board[0, 16] = 0
        raw = encode_rows(board, *args)
        raw[0, 2] = 0xFF  # 8 more occupied squares than piece codes
        with self.assertRaisesRegex(ValueError, "more than 32 pieces"):
            decode_boards(raw)
        with self.assertRaisesRegex(ValueError, "more than 32 pieces"):
            validate_rows(raw)
        self.assertEqual(MAX_PIECES, 32)

    def test_invalid_rows_are_rejected(self):
        board = board_codes(chess.Board())[None, :]
        good = encode_rows(board, [1], [0.25], [1], [5], [1])
        for offset, value, message in ((26, 0x20, "flags"), (26, 0x19, "flags"),
                                       (23, 0x10, "piece codes"), (8, 0x0D, "piece codes")):
            raw = good.copy()
            raw[0, offset] = value
            with self.assertRaisesRegex(ValueError, message):
                validate_rows(raw)
        with self.assertRaisesRegex(ValueError, "results"):
            encode_rows(board, [1], [0.0], [2], [5], [1])
        with self.assertRaisesRegex(ValueError, "phase"):
            encode_rows(board, [1], [0.0], [1], [5], [3])


class ConvertAndTrainTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.root = Path(cls.directory.name)
        positions = random_positions(600, seed=5)
        cls.columns = columns_for(positions, seed=6)
        validation = np.random.default_rng(7).random(len(positions)) < 0.25
        cls.v1 = cls.root / "v1"
        write_v1_dataset(cls.v1, cls.columns, validation)
        cls.compact = cls.root / "compact"
        # Unshuffled: row order follows the v1 split, so training is identical.
        cls.manifest = convert_packed(cls.v1, cls.compact, shuffle_seed=None)
        cls.old = PackedDataset(cls.v1)
        cls.new = PackedDataset(cls.compact)

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def test_manifest_layout_and_rows(self):
        manifest = json.loads((self.compact / "packed.manifest.json").read_text())
        self.assertEqual(manifest["manifest_version"], 2)
        self.assertEqual(manifest["layout"], "compact-v1")
        self.assertEqual(sorted(manifest["files"]), ["rows"])
        self.assertEqual(sorted(p.name for p in self.compact.iterdir()),
                         ["packed.manifest.json", "rows.npy"])
        old_records = json.loads((self.v1 / "packed.manifest.json").read_text())["records"]
        self.assertEqual(manifest["records"], old_records)
        self.assertEqual(manifest["config"], self.old.manifest["config"])
        self.assertEqual(manifest["converted_from"]["manifest_sha256"], self.old.manifest_sha256)
        self.assertEqual(self.new.train_count, len(self.old.train_index))
        np.testing.assert_array_equal(self.new.train_index, np.arange(self.new.train_count))
        np.testing.assert_array_equal(self.new.validation_index,
                                      np.arange(self.new.train_count, 600))
        # Row i of the compact dataset is row (train_index ++ validation_index)[i].
        order = np.concatenate([self.old.train_index, self.old.validation_index])
        old_rows = self.old.rows(np.arange(600))
        new_rows = self.new.rows(np.arange(600))
        for name in new_rows:
            np.testing.assert_array_equal(new_rows[name], old_rows[name][order], name)
        self.assertNotIn("zobrist", new_rows)
        with self.assertRaisesRegex(ValueError, "already exists"):
            convert_packed(self.v1, self.compact)
        with self.assertRaisesRegex(ValueError, "already compact"):
            convert_packed(self.compact, self.root / "again")
        self.assertEqual(manifest["train_order"], {"shuffled": False, "order": "source order"})
        self.assertFalse(self.new.pre_shuffled)
        self.assertFalse(self.old.pre_shuffled)

    def test_tampering_is_detected(self):
        copy = self.root / "tampered"
        shutil.copytree(self.compact, copy)
        rows = np.load(copy / "rows.npy", mmap_mode="r+")
        rows[0, 24] ^= 1
        rows.flush()
        del rows
        with self.assertRaisesRegex(ValueError, "does not match"):
            PackedDataset(copy)
        PackedDataset(copy, verify_hashes=False)

    def test_permutation_and_sample_follow_the_v1_rows(self):
        for seed in (0, 3):
            old = self.old.train_permutation(np.random.default_rng(seed))
            new = self.new.train_permutation(np.random.default_rng(seed))
            self.assertEqual(new.dtype, np.uint32)
            np.testing.assert_array_equal(self.old.train_index[new.astype(np.int64)], old)
            old = self.old.train_sample(np.random.default_rng([seed, 1]), 50)
            new = self.new.train_sample(np.random.default_rng([seed, 1]), 50)
            np.testing.assert_array_equal(self.old.train_index[new], old)

    def test_threaded_batches_match_v1(self):
        index = np.random.default_rng(1).permutation(self.new.train_count)[:257]
        old_index = self.old.train_index[index]
        names = ("board", "side_to_move", "target", "result")
        for halfka, buckets in ((True, 8), (False, 1), (False, 8)):
            expected = RowReader(self.old, 1).batch(old_index, names, buckets, halfka)
            for threads in (1, 3, 16):
                reader = RowReader(self.new, threads)
                columns, inputs = reader.batch(index, names, buckets, halfka)
                reader.close()
                for name in names:
                    np.testing.assert_array_equal(columns[name], expected[0][name])
                for left, right in zip(inputs, expected[1]):
                    if left is None:
                        self.assertIsNone(right)
                    else:
                        self.assertTrue(torch.equal(left, right))

    def test_training_is_identical_to_v1(self):
        out = self.root / "runs"
        for options in (
                dict(accumulator_size=64, hidden_size=16, output_buckets=8, factorizer=True,
                     result_weight=0.3),
                dict(architecture="halfka_v3", accumulator_size=32, output_buckets=8,
                     factorizer=True, learning_rate=0.01)):
            settings = dict(epochs=2, batch_size=64, seed=4, weight_decay=0.5,
                            train_sample_rows=100, **options)
            name = options.get("architecture", "halfkp")
            old = train_packed(self.v1, out / f"{name}-v1.pt", loader_threads=1, **settings)
            new = train_packed(self.compact, out / f"{name}-compact.pt", loader_threads=3,
                               **settings)
            self.assertEqual(_without_timing(old["history"]), _without_timing(new["history"]))
            first, second = (torch.load(out / f"{name}-{kind}.pt", map_location="cpu",
                                        weights_only=False) for kind in ("v1", "compact"))
            for key, value in first["model_state_dict"].items():
                self.assertTrue(torch.equal(value, second["model_state_dict"][key]), key)
            self.assertEqual(first["config"]["dataset_format"], "packed-v1")
            self.assertEqual(second["config"]["dataset_format"], "packed-compact-v1")
            self.assertEqual({k: v for k, v in first["config"].items() if k != "dataset_format"},
                             {k: v for k, v in second["config"].items()
                              if k != "dataset_format"})

    def shuffled(self, name, seed, buckets):
        path = self.root / name
        if not path.exists():
            convert_packed(self.v1, path, shuffle_seed=seed, shuffle_buckets=buckets)
        return path

    def test_shuffle_is_a_seeded_permutation_of_the_train_rows(self):
        plain = np.load(self.compact / "rows.npy")
        train = self.new.train_count
        outputs = {}
        for name, seed, buckets in (("s0-b8", 0, 8), ("s0-b8-again", 0, 8),
                                    ("s1-b8", 1, 8), ("s0-b1", 0, 1)):
            rows = np.load(self.shuffled(name, seed, buckets) / "rows.npy")
            outputs[name] = rows
            # Same rows, each exactly once; validation rows untouched.
            self.assertEqual(sorted(map(bytes, rows[:train])), sorted(map(bytes, plain[:train])))
            np.testing.assert_array_equal(rows[train:], plain[train:])
            self.assertFalse(np.array_equal(rows[:train], plain[:train]))
            # The documented rule, applied directly.
            bucket = shuffle_buckets_of(np.arange(train, dtype=np.uint64), seed, buckets)
            expected = np.concatenate([
                plain[:train][bucket == b][shuffle_bucket_order(b, int((bucket == b).sum()),
                                                                seed)]
                for b in range(buckets)])
            np.testing.assert_array_equal(rows[:train], expected)
            manifest = json.loads((self.root / name / "packed.manifest.json").read_text())
            self.assertEqual(manifest["train_order"]["shuffled"], True)
            self.assertEqual((manifest["train_order"]["seed"], manifest["train_order"]["buckets"]),
                             (seed, buckets))
            self.assertEqual(manifest["records"], self.manifest["records"])
            self.assertTrue(PackedDataset(self.root / name).pre_shuffled)
        np.testing.assert_array_equal(outputs["s0-b8"], outputs["s0-b8-again"])
        self.assertFalse(np.array_equal(outputs["s0-b8"], outputs["s1-b8"]))
        with self.assertRaisesRegex(ValueError, "power of two"):
            convert_packed(self.v1, self.root / "bad", shuffle_buckets=3)

    def test_chunked_epochs_visit_every_train_row_once(self):
        for train, chunk_rows, buffer_chunks in ((1000, 64, 3), (1000, 1000, 1), (7, 2, 2)):
            plan = chunked_epoch_plan(train, np.random.default_rng(5), chunk_rows, buffer_chunks)
            ids = np.concatenate([plan_row_ids(entry) for entry in plan])
            np.testing.assert_array_equal(np.sort(ids), np.arange(train))
            self.assertFalse(train > 64 and np.array_equal(ids, np.arange(train)))
            again = chunked_epoch_plan(train, np.random.default_rng(5), chunk_rows,
                                       buffer_chunks)
            self.assertEqual(plan, again)
            limited = chunked_epoch_plan(train, np.random.default_rng(5), chunk_rows,
                                         buffer_chunks, epoch_rows=train // 2)
            ids = np.concatenate([plan_row_ids(entry) for entry in limited])
            self.assertEqual(len(ids), train // 2)
            self.assertEqual(len(set(ids.tolist())), train // 2)
        # The reader returns exactly those rows, in that order, in full batches.
        data = PackedDataset(self.shuffled("s0-b8", 0, 8))
        rows = np.load(data.directory / "rows.npy")
        plan = chunked_epoch_plan(data.train_count, np.random.default_rng(2), 50, 3)
        for threads in (1, 3):
            reader = RowReader(data, threads)
            batches = list(reader.chunked_batches(plan, 64))
            reader.close()
            self.assertTrue(all(len(batch) == 64 for batch in batches[:-1]))
            ids = np.concatenate([plan_row_ids(entry) for entry in plan])
            np.testing.assert_array_equal(np.concatenate(batches), rows[ids])

    def test_training_on_a_pre_shuffled_dataset(self):
        path = self.shuffled("s0-b8", 0, 8)
        out = self.root / "chunked"
        settings = dict(batch_size=64, seed=4, architecture="halfka_v3", accumulator_size=32,
                        output_buckets=8, factorizer=True, learning_rate=0.01,
                        train_sample_rows=100, chunk_rows=40, buffer_chunks=3)
        serial = train_packed(path, out / "serial.pt", epochs=2, loader_threads=1, **settings)
        threaded = train_packed(path, out / "threaded.pt", epochs=2, loader_threads=3,
                                **settings)
        train_packed(path, out / "resumed.pt", epochs=1, loader_threads=2, **settings)
        resumed = train_packed(path, out / "resumed.pt", epochs=2, resume=True,
                               loader_threads=2, **settings)
        self.assertEqual(_without_timing(serial["history"]), _without_timing(threaded["history"]))
        self.assertEqual(_without_timing(serial["history"]), _without_timing(resumed["history"]))
        self.assertEqual(serial["history"][0]["training_objective"]["rows"],
                         self.new.train_count)
        checkpoints = [torch.load(out / f"{name}.pt", map_location="cpu", weights_only=False)
                       for name in ("serial", "threaded", "resumed")]
        for other in checkpoints[1:]:
            for key, value in checkpoints[0]["model_state_dict"].items():
                self.assertTrue(torch.equal(value, other["model_state_dict"][key]), key)
        self.assertEqual(checkpoints[0]["config"]["train_reading"],
                         {"method": "chunked_sequential", "chunk_rows": 40, "buffer_chunks": 3})
        limited = train_packed(path, out / "limited.pt", epochs=1, epoch_rows=100, **settings)
        self.assertEqual(limited["history"][0]["training_objective"]["rows"], 100)
        self.assertEqual(limited["history"][0]["training_objective"]["batches"], 2)

    def test_dataset_sample_matches_v1(self):
        old_boards, old_side = dataset_sample(self.v1, 40, seed=2)
        new_boards, new_side = dataset_sample(self.compact, 40, seed=2)
        np.testing.assert_array_equal(old_boards, new_boards)
        np.testing.assert_array_equal(old_side, new_side)


def _without_timing(history):
    return [{**entry, "training_objective": {key: value for key, value in
                                            entry["training_objective"].items()
                                            if key != "seconds"}} for entry in history]


@unittest.skipUnless(CONVERTER.is_file(), f"needs {CONVERTER} (set BINPACK_CONVERT)")
class CompactImportTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        # Duplicated chains across chunks, plus a truncated final chunk.
        data = (chunk(OPENING + EN_PASSANT) + chunk(EN_PASSANT + OPENING) + chunk(OPENING)
                + chunk(OPENING + EN_PASSANT)[:30])
        self.source = self.root / "hand.binpack"
        self.source.write_bytes(data)

    def tearDown(self):
        shutil.rmtree(self.root)

    def test_compact_import_matches_converted_v1_with_forced_sharding(self):
        options = dict(converter=CONVERTER, min_ply=0, keep_capture_moves=True,
                       validation_fraction=0.5, split_seed=1)
        legacy = import_binpack(self.source, self.root / "legacy", **options)
        converted = convert_packed(self.root / "legacy", self.root / "converted")
        expected = np.load(self.root / "converted" / "rows.npy")
        self.assertEqual(legacy["records"]["duplicates_dropped"], 9)
        for buckets in (1, 3, 64):
            output = self.root / f"compact-{buckets}"
            manifest = import_binpack(self.source, output, compact=True,
                                      dedupe_buckets=buckets, **options)
            np.testing.assert_array_equal(np.load(output / "rows.npy"), expected)
            self.assertEqual(manifest["records"], converted["records"])
            self.assertEqual(manifest["config"], legacy["config"])
            summary = manifest["binpack_provenance"]["converter_summary"]
            legacy_summary = legacy["binpack_provenance"]["converter_summary"]
            for key in ("decoded", "dropped", "written", "games", "chunks",
                        "chunks_truncated", "written_results", "written_phases"):
                self.assertEqual(summary[key], legacy_summary[key], key)
            dedupe = manifest["binpack_provenance"]["dedupe_pass_summary"]["dedupe"]
            self.assertEqual((dedupe["buckets"], dedupe["duplicates"]), (buckets, 9))
            self.assertFalse(any(path.name.startswith(".") for path in self.root.iterdir()))
        self.assertEqual(sorted(path.name for path in (self.root / "compact-3").iterdir()),
                         ["packed.manifest.json", "rows.npy"])
        # --max-positions stops at the same row as the single-pass import.
        limited = import_binpack(self.source, self.root / "limited", compact=True,
                                 max_positions=4, dedupe_buckets=2, **options)
        legacy_limited = import_binpack(self.source, self.root / "legacy-limited",
                                        max_positions=4, **options)
        self.assertEqual(limited["records"], legacy_limited["records"])
        self.assertEqual(limited["binpack_provenance"]["converter_summary"]["dropped"],
                         legacy_limited["binpack_provenance"]["converter_summary"]["dropped"])
        with self.assertRaisesRegex(ValueError, "compact dataset"):
            import_binpack(self.source, self.root / "excluded", compact=True,
                           exclude_packed=[self.root / "compact-3"], **options)
        # A compact import excluding a v1 dataset keeps nothing here.
        with self.assertRaisesRegex(ValueError, "no positions"):
            import_binpack(self.source, self.root / "none", compact=True,
                           exclude_packed=[self.root / "legacy"], **options)
        self.assertFalse((self.root / "none").exists())
        self.assertFalse((self.root / ".none.staging").exists())

    def test_pre_shuffled_import_matches_converted_v1(self):
        # About 400 single-position chains from random games, then the same
        # chains again (all duplicates), so the C++ shuffle has rows to move.
        rng = random.Random(3)
        chains = []
        for board in random_positions(600, seed=8):
            moves = [move for move in board.legal_moves if not move.promotion
                     and not board.is_castling(move) and not board.is_en_passant(move)]
            if board.is_check() or not moves or len(chains) >= 400:
                continue
            move = rng.choice(moves)
            chains.append(chain(board.fen(), move16(move.from_square, move.to_square),
                                rng.randrange(-900, 900), 20 + board.ply(),
                                rng.choice((-1, 0, 1))))
        payload = b"".join(chains)
        source = self.root / "many.binpack"
        source.write_bytes(chunk(payload) + chunk(payload))
        options = dict(converter=CONVERTER, min_ply=0, validation_fraction=0.2)
        import_binpack(source, self.root / "legacy", **options)
        plain = import_binpack(source, self.root / "plain", compact=True, shuffle_seed=None,
                               **options)
        self.assertEqual(plain["train_order"]["shuffled"], False)
        train = plain["records"]["train"]
        self.assertGreater(train, 200)
        unshuffled = np.load(self.root / "plain" / "rows.npy")
        for seed, buckets in ((0, 128), (7, 4), (0, 1)):
            name = f"s{seed}-b{buckets}"
            manifest = import_binpack(source, self.root / name, compact=True,
                                      shuffle_seed=seed, shuffle_buckets=buckets, **options)
            convert_packed(self.root / "legacy", self.root / f"c-{name}", shuffle_seed=seed,
                           shuffle_buckets=buckets)
            rows = np.load(self.root / name / "rows.npy")
            np.testing.assert_array_equal(rows, np.load(self.root / f"c-{name}" / "rows.npy"))
            self.assertEqual(manifest["train_order"],
                             {"shuffled": True, "seed": seed, "buckets": buckets,
                              "rule": manifest["train_order"]["rule"]})
            self.assertEqual(sorted(map(bytes, rows[:train])),
                             sorted(map(bytes, unshuffled[:train])))
            np.testing.assert_array_equal(rows[train:], unshuffled[train:])
            self.assertFalse(np.array_equal(rows[:train], unshuffled[:train]))
        self.assertFalse(any(path.name.startswith(".") for path in self.root.iterdir()))

    def test_compact_import_trains_end_to_end(self):
        for split_seed in range(20):  # the first seed that puts a game in each split
            output = self.root / f"compact-{split_seed}"
            records = import_binpack(self.source, output, converter=CONVERTER, min_ply=0,
                                     keep_capture_moves=True, validation_fraction=0.5,
                                     split_seed=split_seed, compact=True)["records"]
            if records["train"] and records["validation"]:
                break
        report = train_packed(output, self.root / "run.pt", epochs=1, batch_size=4,
                              architecture="halfka_v3", accumulator_size=32, output_buckets=8,
                              seed=0, train_sample_rows=4)
        self.assertEqual(len(report["history"]), 1)
        self.assertTrue(np.isfinite(report["history"][0]["validation"]["mse"]))


if __name__ == "__main__":
    unittest.main()
