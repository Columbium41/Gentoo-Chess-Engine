import contextlib
import io
import json
import random
import shutil
import tempfile
import unittest
from pathlib import Path

import chess
import numpy as np
import torch

from training.generate_positions import _provenance, generate_shard
from training.nnue.dataset import read_dataset
from training.nnue.export import export_checkpoint
from training.nnue.features import feature_indices
from training.nnue.manifest import prepare_dataset
from training.nnue.model import NnueModel
from training.nnue.packed import (NO_RESULT, PackedDataset, build_packed, halfkp_bags,
                                  white_material)
from training.nnue.train_packed import (blended_targets, evaluate_packed, resolve_device,
                                        train_packed)
from training.nnue.train_packed import main as train_packed_main
from training.nnue.parity import _make_model
from training.nnue.validate import _predictions, validate_model
from training.tests.test_real_export_parity import CppParityAssertions
from training.tests.test_position_data import CONFIG, FakeEngine, FakeTeacher


def board_bytes(board):
    codes = bytearray(64)
    for square, piece in board.piece_map().items():
        codes[square] = piece.piece_type + (0 if piece.color else 6)
    return bytes(codes)


def random_boards(count, seed=7):
    rng = random.Random(seed)
    boards = []
    while len(boards) < count:
        board = chess.Board()
        for _ in range(rng.randrange(0, 120)):
            moves = list(board.legal_moves)
            if not moves:
                break
            board.push(rng.choice(moves))
        boards.append(board)
    return boards


class FeatureTest(unittest.TestCase):
    def test_bags_match_reference_features(self):
        boards = random_boards(200)
        packed = np.frombuffer(b"".join(map(board_bytes, boards)), dtype=np.uint8).reshape(-1, 64)
        white, black, offsets = halfkp_bags(packed)
        ends = [*offsets[1:], len(white)]
        for row, board in enumerate(boards):
            expected_white, expected_black = feature_indices(board)
            span = slice(offsets[row], ends[row])
            self.assertEqual(sorted(white[span].tolist()), expected_white)
            self.assertEqual(sorted(black[span].tolist()), expected_black)
            material = sum((1, 3, 3, 5, 9, 0)[p.piece_type - 1] * (1 if p.color else -1)
                           for p in board.piece_map().values())
            self.assertEqual(white_material(packed[row:row + 1])[0], material)

    def test_missing_king_is_rejected(self):
        board = np.zeros((1, 64), dtype=np.uint8)
        board[0, 4] = 6
        with self.assertRaisesRegex(ValueError, "king"):
            halfkp_bags(board)

    def test_forward_bags_matches_forward(self):
        boards = random_boards(64, seed=3)
        packed = np.frombuffer(b"".join(map(board_bytes, boards)), dtype=np.uint8).reshape(-1, 64)
        white, black, offsets = halfkp_bags(packed)
        side = torch.tensor([board.turn for board in boards])
        for options in ({}, {"factorizer": True}, {"tied_perspectives": True}):
            torch.manual_seed(1)
            model = NnueModel(accumulator_size=8, hidden_size=4, **options)
            if model.factor_transformer is not None:
                torch.nn.init.uniform_(model.factor_transformer.weight, -0.01, 0.01)
            batch = [(*feature_indices(board), board.turn) for board in boards]
            with torch.no_grad():
                expected = _predictions(model, batch)
                actual = model.forward_bags(torch.from_numpy(white), torch.from_numpy(black),
                                            torch.from_numpy(offsets), side).flatten()
            torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)

    def test_blended_targets(self):
        targets = np.array([0.5, -0.2, 0.9], dtype=np.float32)
        results = np.array([1, NO_RESULT, -1], dtype=np.int8)
        np.testing.assert_allclose(blended_targets(targets, results, 0.0), targets)
        np.testing.assert_allclose(blended_targets(targets, results, 0.25),
                                   [0.625, -0.2, 0.425], rtol=1e-6)


class PackedDatasetTest(CppParityAssertions, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        root = Path(cls.directory.name)
        provenance = _provenance(dict(CONFIG, games_per_shard=6))
        config = dict(CONFIG, games_per_shard=6)
        for index, white_cp in ((0, 1200), (1, 0)):
            generate_shard(FakeEngine(), FakeTeacher(white_cp), index, root / "a", config,
                           provenance)
        shutil.copytree(root / "a", root / "b")
        cls.root = root
        cls.packed = root / "packed"
        cls.manifest = build_packed([root / "a", root / "b"], cls.packed,
                                    validation_fraction=0.3, seed=0)
        cls.data = PackedDataset(cls.packed)

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def source_records(self, directory="a"):
        records = []
        for path in sorted((self.root / directory).glob("*.jsonl.gz")):
            import gzip
            with gzip.open(path, "rb") as handle:
                records.extend(json.loads(line) for line in handle)
        return records

    def test_rows_match_sources_and_duplicates_are_dropped(self):
        source = self.source_records()
        records = self.manifest["records"]
        self.assertEqual(records["input"], 2 * len(source))
        self.assertEqual(records["total"], len({item["zobrist"] for item in source}))
        self.assertEqual([shard["kept"] for shard in self.manifest["shards"][2:]], [0, 0])
        by_key = {}
        for item in source:
            by_key.setdefault(item["zobrist"], item)
        rows = self.data.rows(np.arange(records["total"]))
        for row, key in enumerate(rows["zobrist"].tolist()):
            item = by_key[key]
            board = chess.Board(item["fen"])
            self.assertEqual(rows["board"][row].tobytes(), board_bytes(board))
            self.assertEqual(bool(rows["side_to_move"][row]), board.turn)
            self.assertAlmostEqual(float(rows["target"][row]), item["target"], places=6)
            self.assertEqual(int(rows["result"][row]), item["result_stm"])

    def test_split_keeps_games_together(self):
        source = self.source_records()
        games = {item["zobrist"]: item["game_id"] for item in source}
        zobrist = self.data.arrays["zobrist"]
        train = {games[int(zobrist[i])] for i in self.data.train_index}
        validation = {games[int(zobrist[i])] for i in self.data.validation_index}
        self.assertTrue(train and validation)
        self.assertFalse(train & validation)

    def test_tampering_and_existing_output_are_rejected(self):
        copy = self.root / "tampered"
        shutil.copytree(self.packed, copy)
        target = np.load(copy / "target.npy", mmap_mode="r+")
        target[0] = 0.123
        target.flush()
        del target
        with self.assertRaisesRegex(ValueError, "does not match"):
            PackedDataset(copy)
        with self.assertRaisesRegex(ValueError, "already exists"):
            build_packed([self.root / "a"], self.packed)

    def test_evaluation_matches_validate_model(self):
        directory = self.root / "handoff"
        prepare_dataset(self.root / "a" / "selfplay-00000.jsonl.gz",
                        self.root / "a" / "selfplay-00000.manifest.json",
                        directory / "t.nnd", directory / "v.nnd", directory / "d.json",
                        validation_fraction=0.5, seed=0)
        keys = {record.zobrist for record in read_dataset(directory / "v.nnd")}
        index = np.flatnonzero(np.isin(self.data.arrays["zobrist"], list(keys)))
        self.assertEqual(len(index), len(keys))
        torch.manual_seed(0)
        model = NnueModel(accumulator_size=8, hidden_size=4)
        expected = validate_model(directory / "v.nnd", model, {"batch_size": 16})
        actual = evaluate_packed(model, self.data, index, 16)
        for key in ("count", "sign_accuracy", "sign_confusion"):
            self.assertEqual(actual[key], expected[key], key)
        for key in ("mse", "mae", "bias", "calibration_error"):
            self.assertAlmostEqual(actual[key], expected[key], places=5)
        self.assertEqual(actual["by_material"].keys(), expected["by_material"].keys())
        self.assertEqual(actual["by_phase"].keys(), expected["by_phase"].keys())

    def test_training_resumes_deterministically_and_exports(self):
        out = self.root / "runs"
        options = dict(batch_size=32, accumulator_size=64, hidden_size=16, seed=4,
                       result_weight=0.3, factorizer=True, train_sample_rows=50)
        straight = train_packed(self.packed, out / "a.pt", epochs=2, **options)
        train_packed(self.packed, out / "b.pt", epochs=1, **options)
        resumed = train_packed(self.packed, out / "b.pt", epochs=2, resume=True, **options)
        self.assertEqual([entry["validation"]["mse"] for entry in straight["history"]],
                         [entry["validation"]["mse"] for entry in resumed["history"]])
        self.assertIn("train_sample", straight["history"][0])
        metrics = json.loads((out / "a.metrics.json").read_text())
        self.assertEqual(metrics["metrics"], straight["validation"])
        self.assertEqual(metrics["count"], len(self.data.validation_index))
        export_checkpoint(out / "a.pt", out / "a.nnue", out / "a.manifest.json",
                          transformer_scale=0.0001, dense_scale=0.0001, output_scale=100.0)
        exported = json.loads((out / "a.manifest.json").read_text())
        self.assertNotIn("lr_decay", exported["training"]["config"])
        self.assertEqual(exported["training"]["dataset_manifest_sha256"],
                         self.data.manifest_sha256)

    def test_tiny_512_32_training_exports_and_matches_cpp(self):
        # A 512/32 network trained for a few steps with the champion recipe
        # flags exports in the unchanged v1 int16 format at the champion
        # scales, and the C++ runtime evaluates it (full refresh and
        # incremental StateInfo updates) within the standard parity tolerances.
        out = self.root / "wide"
        report = train_packed(self.packed, out / "w.pt", epochs=1, batch_size=32,
                              accumulator_size=512, hidden_size=32, seed=5,
                              learning_rate=0.01, factorizer=True, weight_decay=0.5,
                              train_sample_rows=50)
        self.assertEqual(len(report["history"]), 1)
        export_checkpoint(out / "w.pt", out / "w.nnue", out / "w.manifest.json",
                          transformer_scale=0.0001, dense_scale=0.0001, output_scale=100.0)
        exported = json.loads((out / "w.manifest.json").read_text())
        self.assertEqual(exported["architecture"],
                         {"feature_count": 40960, "accumulator_size": 512, "hidden_size": 32,
                          "layers": [1024, 32, 32, 1]})
        model, architecture, _ = _make_model(out / "w.pt")
        self.assertEqual(architecture, (40960, 512, 32))
        # Training moved the biases away from their constant 0.5 initialisation.
        self.assertFalse(torch.all(model.white_bias == 0.5))
        header = self._assert_export_matches_cpp(model, out / "w.nnue", output_scale=100.0,
                                                 checkpoint_tolerance=1.0)
        self.assertEqual((header.accumulator_size, header.hidden_size), (512, 32))
        self.assertEqual(header.payload_size,
                         2 * (2 * 512 + 2 * 40960 * 512 + 32 * 1024 + 32 + 32 * 32 + 32 + 32 + 1))

    def test_device_flag_resolution(self):
        self.assertEqual(resolve_device("cpu"), "cpu")
        self.assertEqual(resolve_device("auto"),
                         "mps" if torch.backends.mps.is_available() else "cpu")
        with self.assertRaisesRegex(ValueError, "device must be"):
            resolve_device("cuda")
        if not torch.backends.mps.is_available():
            with self.assertRaisesRegex(ValueError, "not available"):
                resolve_device("mps")
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            train_packed_main([str(self.packed), str(self.root / "cli.pt"), "--epochs", "1",
                               "--device", "cuda"])

    def test_loader_threads_leave_cpu_training_unchanged(self):
        # The threaded row gather and prefetch thread return the same batches,
        # so a CPU run is bit-for-bit identical, and its config has no device.
        out = self.root / "loader"
        options = dict(epochs=2, batch_size=32, accumulator_size=64, hidden_size=16, seed=3,
                       factorizer=True, weight_decay=0.5, output_buckets=8,
                       train_sample_rows=50)
        serial = train_packed(self.packed, out / "serial.pt", loader_threads=1, **options)
        threaded = train_packed(self.packed, out / "threaded.pt", loader_threads=4,
                                device="cpu", **options)
        self.assertEqual(serial["history"][-1]["validation"],
                         threaded["history"][-1]["validation"])
        first, second = (torch.load(out / name, map_location="cpu", weights_only=False)
                         for name in ("serial.pt", "threaded.pt"))
        self.assertNotIn("device", first["config"])
        self.assertEqual(first["config"], second["config"])
        for key, value in first["model_state_dict"].items():
            self.assertTrue(torch.equal(value, second["model_state_dict"][key]), key)

    @unittest.skipUnless(torch.backends.mps.is_available(), "mps is not available")
    def test_mps_training_matches_cpu_resumes_and_exports(self):
        out = self.root / "mps"
        options = dict(batch_size=32, accumulator_size=64, hidden_size=16, seed=6,
                       factorizer=True, weight_decay=0.5, output_buckets=8,
                       train_sample_rows=50)
        cpu = train_packed(self.packed, out / "cpu.pt", epochs=2, **options)
        mps = train_packed(self.packed, out / "mps.pt", epochs=2, device="mps", **options)
        # Same initial weights and batches; only float32 rounding differs.
        for left, right in zip(cpu["history"], mps["history"]):
            self.assertAlmostEqual(left["validation"]["mse"], right["validation"]["mse"],
                                   places=4)
        checkpoint = torch.load(out / "mps.pt", map_location="cpu", weights_only=False)
        self.assertEqual(checkpoint["config"]["device"], "mps")
        for state in (checkpoint["model_state_dict"],
                      *checkpoint["optimizer_state_dict"]["state"].values()):
            self.assertEqual({value.device.type for value in state.values()
                              if torch.is_tensor(value)}, {"cpu"})
        train_packed(self.packed, out / "resumed.pt", epochs=1, device="mps", **options)
        resumed = train_packed(self.packed, out / "resumed.pt", epochs=2, device="mps",
                               resume=True, **options)
        self.assertEqual([entry["epoch"] for entry in resumed["history"]], [1, 2])
        with self.assertRaisesRegex(ValueError, "configuration"):
            train_packed(self.packed, out / "resumed.pt", epochs=3, resume=True, **options)
        export_checkpoint(out / "mps.pt", out / "mps.nnue", out / "mps.manifest.json",
                          transformer_scale=0.0001, dense_scale=0.0001, output_scale=100.0)
        exported = json.loads((out / "mps.manifest.json").read_text())
        self.assertEqual(exported["training"]["config"]["device"], "mps")
        model, _, _ = _make_model(out / "mps.pt")
        header = self._assert_export_matches_cpp(model, out / "mps.nnue", output_scale=100.0,
                                                 checkpoint_tolerance=1.0)
        self.assertEqual(header.output_buckets, 8)

    def test_lr_decay_is_per_epoch_and_resume_safe(self):
        out = self.root / "decay"
        options = dict(batch_size=32, accumulator_size=8, hidden_size=4, seed=2,
                       allow_fixture=True, lr_decay=0.5, train_sample_rows=50)
        straight = train_packed(self.packed, out / "a.pt", epochs=3, **options)
        self.assertEqual([entry["training_objective"]["learning_rate"]
                          for entry in straight["history"]], [0.001, 0.0005, 0.00025])
        train_packed(self.packed, out / "b.pt", epochs=1, **options)
        resumed = train_packed(self.packed, out / "b.pt", epochs=3, resume=True, **options)
        self.assertEqual([entry["validation"]["mse"] for entry in straight["history"]],
                         [entry["validation"]["mse"] for entry in resumed["history"]])
        with self.assertRaisesRegex(ValueError, "lr_decay"):
            train_packed(self.packed, out / "c.pt", epochs=1, **dict(options, lr_decay=0.0))

    def write_challenge(self, directory, parents, packed=None):
        directory.mkdir(parents=True, exist_ok=True)
        from training.nnue.sample_positions import zobrist_key
        lines = []
        for index, parent in enumerate(parents):
            move = sorted(move.uci() for move in parent.legal_moves)[0]
            child = parent.copy()
            child.push_uci(move)
            lines.append(json.dumps({
                "fen": child.fen(), "zobrist": zobrist_key(chess.Board(child.fen())),
                "parent_fen": parent.fen(),
                "parent_zobrist": zobrist_key(chess.Board(parent.fen())),
                "moves": [move], "game_id": f"challenge-{index}"}))
        labels = directory / "challenge-descendants.labeled.jsonl"
        labels.write_text("\n".join(lines) + "\n")
        from training.nnue.parity import _sha256
        digest = _sha256(labels)
        (directory / "challenge.dataset.manifest.json").write_text(json.dumps({
            "kind": "nnue-held-out-continuation-challenge", "input_sha256": digest,
            "excluded_from_training_and_checkpoint_selection": True}))
        (directory / "challenge-descendants.label-manifest.json").write_text(
            json.dumps({"output_sha256": digest}))
        manifest = (packed or self.packed) / "packed.manifest.json"
        return labels, {"dataset_manifest": {"path": str(manifest), "sha256": _sha256(manifest)}}

    def test_parity_heldout_proof_for_packed_candidates(self):
        from training.nnue.parity import _heldout_cases
        parents = [board for board in random_boards(40, seed=11) if board.ply() >= 20
                   and not board.is_game_over()][:20]
        labels, candidate = self.write_challenge(self.root / "challenge", parents)
        selected, proof = _heldout_cases(labels, candidate)
        self.assertEqual(len(selected), 16)
        self.assertEqual(proof["proof_method"], "packed-train-key-disjoint")
        self.assertEqual(proof["candidate_train_records"], len(self.data.train_index))
        self.assertEqual(proof["candidate_packed_train_index"]["sha256"],
                         self.data.file_sha256("train_index"))

        train_row = int(self.data.train_index[0])
        key = int(self.data.arrays["zobrist"][train_row])
        fen = next(item["fen"] for item in self.source_records() if item["zobrist"] == key)
        leaked = chess.Board(fen)
        labels, candidate = self.write_challenge(self.root / "leak", [leaked, *parents])
        selected, proof = _heldout_cases(labels, candidate)
        self.assertEqual(sum(proof["excluded_train_overlap_rows"].values()), 1)
        self.assertEqual(proof["eligible_rows"], len(parents))
        self.assertNotIn("challenge-0", {row["game_id"] for row in selected})
        labels, candidate = self.write_challenge(self.root / "short", [leaked, *parents[:15]])
        with self.assertRaisesRegex(ValueError, "fewer than 16"):
            _heldout_cases(labels, candidate)

    def test_parity_heldout_proof_for_compact_candidates(self):
        # A compact dataset has no Zobrist column: the proof compares boards
        # and side to move against the train rows instead, with the same
        # exclusions and selection as the key-based proof.
        from training.nnue.compact import convert_packed
        from training.nnue.parity import _heldout_cases
        compact = self.root / "compact-parity"
        if not compact.exists():
            convert_packed(self.packed, compact)
        parents = [board for board in random_boards(40, seed=11) if board.ply() >= 20
                   and not board.is_game_over()][:20]
        labels, candidate = self.write_challenge(self.root / "c-challenge", parents)
        key_selected, _ = _heldout_cases(labels, candidate)
        labels, candidate = self.write_challenge(self.root / "c-challenge", parents, compact)
        selected, proof = _heldout_cases(labels, candidate)
        self.assertEqual(selected, key_selected)
        self.assertEqual(proof["proof_method"], "packed-train-board-disjoint")
        self.assertEqual(proof["candidate_train_records"], len(self.data.train_index))
        self.assertNotIn("candidate_packed_zobrist", proof)
        self.assertEqual(proof["candidate_packed_rows"]["sha256"],
                         json.loads((compact / "packed.manifest.json").read_text())
                         ["files"]["rows"]["sha256"])

        train_row = int(self.data.train_index[0])
        key = int(self.data.arrays["zobrist"][train_row])
        fen = next(item["fen"] for item in self.source_records() if item["zobrist"] == key)
        leaked = chess.Board(fen)
        labels, candidate = self.write_challenge(self.root / "c-leak", [leaked, *parents],
                                                 compact)
        selected, proof = _heldout_cases(labels, candidate)
        self.assertEqual(sum(proof["excluded_train_overlap_rows"].values()), 1)
        self.assertEqual(proof["eligible_rows"], len(parents))
        self.assertNotIn("challenge-0", {row["game_id"] for row in selected})


if __name__ == "__main__":
    unittest.main()
