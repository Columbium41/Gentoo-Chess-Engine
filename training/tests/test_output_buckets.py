"""Output buckets: bucket formula, model routing, v2 export round trip, parity.

The C++ helper tests need ``NNUE_EXPORT_INTEGRATION_TEST`` and
``NNUE_TRANSITION_TEST`` (or ``build/``) helpers built from current sources.
"""

import json
import shutil
import struct
import tempfile
import unittest
from pathlib import Path

import chess
import numpy as np
import torch

from training.generate_positions import _provenance, generate_shard
from training.nnue.export import export_checkpoint
from training.nnue.features import feature_indices
from training.nnue.format import encode_weight_file, read_header, read_weight_file
from training.nnue.model import NnueModel
from training.nnue.network_manifest import verify_network_manifest
from training.nnue.packed import PackedDataset, build_packed, halfkp_bags, output_buckets
from training.nnue.parity import (_make_model, evaluate_exported, run_parity,
                                  verify_parity_report)
from training.nnue.spec import MAX_OUTPUT_BUCKETS, OUTPUT_BUCKET_FORMULA, output_bucket
from training.nnue.train_packed import train_packed
from training.tests.test_packed import board_bytes, random_boards
from training.tests.test_position_data import CONFIG, FakeEngine, FakeTeacher
from training.tests.test_real_export_parity import CppParityAssertions, _binary


def packed_boards(boards):
    return np.frombuffer(b"".join(map(board_bytes, boards)), dtype=np.uint8).reshape(-1, 64)


def endgame_boards(count, seed=5):
    """Random games driven toward low material by preferring captures."""
    import random
    rng = random.Random(seed)
    boards = []
    while len(boards) < count:
        board = chess.Board()
        for _ in range(rng.randrange(20, 200)):
            moves = list(board.legal_moves)
            if not moves:
                break
            captures = [move for move in moves if board.is_capture(move)]
            board.push(rng.choice(captures if captures and rng.random() < 0.8 else moves))
        if not board.is_game_over():
            boards.append(board)
    return boards


class BucketFormulaTest(unittest.TestCase):
    def test_formula_matches_popcount_rule(self):
        for pieces in range(31):
            self.assertEqual(output_bucket(pieces, 8), (pieces + 2 - 1) // 4)
            self.assertEqual(output_bucket(pieces, 1), 0)
        self.assertEqual(output_bucket(30, 8), 7)
        self.assertEqual(output_bucket(0, 8), 0)
        self.assertEqual(output_bucket(40, 8), 7)
        self.assertEqual(output_bucket(14, 4), 1)
        self.assertIn("popcount(occupied)", OUTPUT_BUCKET_FORMULA)

    def test_packed_buckets_match_feature_counts(self):
        boards = random_boards(100, seed=9) + endgame_boards(60)
        buckets = output_buckets(packed_boards(boards), 8)
        expected = [output_bucket(len(feature_indices(board)[0]), 8) for board in boards]
        self.assertEqual(buckets.tolist(), expected)
        self.assertGreaterEqual(len(set(expected)), 5)
        self.assertEqual(output_buckets(packed_boards(boards), 1).tolist(), [0] * len(boards))


class BucketedModelTest(unittest.TestCase):
    def test_single_bucket_model_is_unchanged(self):
        torch.manual_seed(3)
        default = NnueModel(accumulator_size=8, hidden_size=4)
        torch.manual_seed(3)
        explicit = NnueModel(accumulator_size=8, hidden_size=4, output_buckets=1)
        self.assertEqual(default.state_dict().keys(), explicit.state_dict().keys())
        for key, value in default.state_dict().items():
            self.assertTrue(torch.equal(value, explicit.state_dict()[key]), key)
        self.assertEqual(tuple(default.linear1.weight.shape), (4, 16))
        self.assertEqual(tuple(default.output.weight.shape), (1, 4))

    def test_invalid_bucket_counts_are_rejected(self):
        for buckets in (0, MAX_OUTPUT_BUCKETS + 1, True):
            with self.assertRaisesRegex(ValueError, "output_buckets"):
                NnueModel(accumulator_size=8, hidden_size=4, output_buckets=buckets)

    def test_rows_route_through_their_bucket(self):
        boards = random_boards(40, seed=4) + endgame_boards(40, seed=6)
        packed = packed_boards(boards)
        white, black, offsets = halfkp_bags(packed)
        side = torch.tensor([board.turn for board in boards])
        buckets = 8
        for options in ({}, {"factorizer": True}, {"tied_perspectives": True}):
            torch.manual_seed(2)
            model = NnueModel(accumulator_size=8, hidden_size=4, output_buckets=buckets,
                              **options)
            if model.factor_transformer is not None:
                torch.nn.init.uniform_(model.factor_transformer.weight, -0.01, 0.01)
            with torch.no_grad():
                explicit = model.forward_bags(
                    torch.from_numpy(white), torch.from_numpy(black), torch.from_numpy(offsets),
                    side, torch.from_numpy(output_buckets(packed, buckets))).flatten()
                derived = model.forward_bags(
                    torch.from_numpy(white), torch.from_numpy(black), torch.from_numpy(offsets),
                    side).flatten()
                torch.testing.assert_close(explicit, derived, rtol=0, atol=0)
                state = model.state_dict()
                for row, board in enumerate(boards):
                    features = feature_indices(board)
                    single = model(features[0:1], features[1:2], board.turn).item()
                    self.assertAlmostEqual(single, float(explicit[row]), places=5)
                    # Equal to a single-bucket model holding only that bucket's stack.
                    bucket = output_bucket(len(features[0]), buckets)
                    sliced = NnueModel(accumulator_size=8, hidden_size=4, **options)
                    hidden = slice(bucket * 4, bucket * 4 + 4)
                    sliced_state = dict(state)
                    sliced_state.update({
                        "linear1.weight": state["linear1.weight"][hidden],
                        "linear1.bias": state["linear1.bias"][hidden],
                        "linear2.weight": state["linear2.weight"][hidden],
                        "linear2.bias": state["linear2.bias"][hidden],
                        "output.weight": state["output.weight"][bucket:bucket + 1],
                        "output.bias": state["output.bias"][bucket:bucket + 1],
                    })
                    sliced.load_state_dict(sliced_state)
                    expected = sliced([features[0]], [features[1]], board.turn).item()
                    self.assertAlmostEqual(expected, float(explicit[row]), places=5)

    def test_gradients_reach_only_used_buckets(self):
        boards = [chess.Board()] * 4  # every row in bucket 7
        packed = packed_boards(boards)
        white, black, offsets = halfkp_bags(packed)
        torch.manual_seed(0)
        model = NnueModel(accumulator_size=8, hidden_size=4, output_buckets=8)
        prediction = model.forward_bags(torch.from_numpy(white), torch.from_numpy(black),
                                        torch.from_numpy(offsets), torch.ones(4, dtype=torch.bool))
        prediction.sum().backward()
        gradient = model.output.weight.grad
        self.assertTrue(torch.all(gradient[:7] == 0))
        self.assertTrue(torch.any(gradient[7] != 0))


class WeightFormatTest(unittest.TestCase):
    def values(self, buckets, hidden=2, accumulator=4):
        return {
            "white_bias": [0.0] * accumulator, "black_bias": [0.0] * accumulator,
            "white_transformer": [0.0] * (40960 * accumulator),
            "black_transformer": [0.0] * (40960 * accumulator),
            "linear1": [0.0] * (buckets * hidden * accumulator * 2),
            "linear1_bias": [0.0] * (buckets * hidden),
            "linear2": [0.0] * (buckets * hidden * hidden),
            "linear2_bias": [0.0] * (buckets * hidden),
            "output": [0.0] * (buckets * hidden),
            "output_bias": ([0.25 * bucket for bucket in range(buckets)] if buckets > 1
                            else 0.5),
        }

    def encode(self, buckets):
        return encode_weight_file(self.values(buckets), feature_count=40960, accumulator_size=4,
                                  hidden_size=2, transformer_scale=0.25, dense_scale=0.25,
                                  output_scale=100.0, output_buckets=buckets)

    def test_v2_header_round_trip_and_hand_built_scores(self):
        data, header = self.encode(8)
        self.assertEqual(header.version, 2)
        self.assertEqual(header.output_buckets, 8)
        self.assertEqual(struct.unpack_from("<H", data, 8)[0], 2)
        self.assertEqual(struct.unpack_from("<H", data, 26)[0], 8)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "v2.nnue"
            path.write_bytes(data)
            self.assertEqual(read_header(path), header)
            decoded_header, values = read_weight_file(path)
            self.assertEqual(decoded_header.output_buckets, 8)
            self.assertEqual(values["output_bias"], [0.25 * bucket for bucket in range(8)])
            for board in (chess.Board(), chess.Board("4k3/8/8/8/8/8/8/4K3 w - - 0 1"),
                          chess.Board("4k3/pp6/8/8/8/8/PP6/4K3 w - - 0 1")):
                bucket = output_bucket(len(feature_indices(board)[0]), 8)
                self.assertAlmostEqual(evaluate_exported(decoded_header, values, board),
                                       25.0 * bucket, places=5)

    def test_single_bucket_is_v1(self):
        data, header = self.encode(1)
        self.assertEqual(header.version, 1)
        self.assertEqual(header.output_buckets, 1)
        self.assertEqual(struct.unpack_from("<H", data, 26)[0], 0)
        legacy, _ = encode_weight_file(self.values(1), feature_count=40960, accumulator_size=4,
                                       hidden_size=2, transformer_scale=0.25, dense_scale=0.25,
                                       output_scale=100.0)
        self.assertEqual(data, legacy)

    def test_bad_v2_headers_are_rejected(self):
        data, _ = self.encode(8)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.nnue"
            for buckets in (0, 1, 9):
                corrupt = bytearray(data)
                struct.pack_into("<H", corrupt, 26, buckets)
                path.write_bytes(corrupt)
                with self.assertRaisesRegex(ValueError, "output bucket count"):
                    read_header(path)
            corrupt = bytearray(data)
            struct.pack_into("<H", corrupt, 26, 4)
            path.write_bytes(corrupt)
            with self.assertRaisesRegex(ValueError, "payload size"):
                read_header(path)
        with self.assertRaisesRegex(ValueError, "one value per output bucket"):
            values = self.values(8)
            values["output_bias"] = 0.0
            encode_weight_file(values, feature_count=40960, accumulator_size=4, hidden_size=2,
                               transformer_scale=0.25, dense_scale=0.25, output_scale=100.0,
                               output_buckets=8)


class BucketedTrainingTest(CppParityAssertions, unittest.TestCase):
    """Smoke-train a 64/16 network with 8 buckets, export v2, and run parity."""

    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        root = Path(cls.directory.name)
        provenance = _provenance(dict(CONFIG, games_per_shard=6))
        config = dict(CONFIG, games_per_shard=6)
        for index, white_cp in ((0, 1200), (1, 0)):
            generate_shard(FakeEngine(), FakeTeacher(white_cp), index, root / "a", config,
                           provenance)
        cls.root = root
        cls.packed = root / "packed"
        build_packed([root / "a"], cls.packed, validation_fraction=0.3, seed=0)
        cls.data = PackedDataset(cls.packed)
        cls.options = dict(batch_size=32, accumulator_size=64, hidden_size=16, seed=4,
                           factorizer=True, train_sample_rows=50, learning_rate=0.01)
        cls.checkpoint = root / "runs" / "b8.pt"
        cls.report = train_packed(cls.packed, cls.checkpoint, epochs=1, output_buckets=8,
                                  **cls.options)
        cls.network = root / "runs" / "b8.nnue"
        cls.manifest = root / "runs" / "b8.manifest.json"
        export_checkpoint(cls.checkpoint, cls.network, cls.manifest, transformer_scale=0.0001,
                          dense_scale=0.0001, output_scale=100.0)

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def test_config_and_single_bucket_run_are_unchanged(self):
        checkpoint = torch.load(self.checkpoint, map_location="cpu", weights_only=False)
        self.assertEqual(checkpoint["config"]["output_buckets"], 8)
        self.assertEqual(checkpoint["config"]["output_bucket_formula"], OUTPUT_BUCKET_FORMULA)
        self.assertEqual(tuple(checkpoint["model_state_dict"]["linear1.weight"].shape),
                         (8 * 16, 128))
        self.assertEqual(tuple(checkpoint["model_state_dict"]["output.bias"].shape), (8,))
        default = train_packed(self.packed, self.root / "runs" / "d.pt", epochs=1,
                               **self.options)
        single = train_packed(self.packed, self.root / "runs" / "s.pt", epochs=1,
                              output_buckets=1, **self.options)
        self.assertEqual(default["history"][0]["validation"],
                         single["history"][0]["validation"])
        first = torch.load(self.root / "runs" / "d.pt", map_location="cpu", weights_only=False)
        second = torch.load(self.root / "runs" / "s.pt", map_location="cpu", weights_only=False)
        self.assertEqual(first["config"], second["config"])
        self.assertNotIn("output_buckets", first["config"])
        for key, value in first["model_state_dict"].items():
            self.assertTrue(torch.equal(value, second["model_state_dict"][key]), key)
        for name in ("d", "s"):
            export_checkpoint(self.root / "runs" / f"{name}.pt",
                              self.root / "runs" / f"{name}.nnue",
                              self.root / "runs" / f"{name}.manifest.json",
                              transformer_scale=0.0001, dense_scale=0.0001, output_scale=100.0)
        self.assertEqual((self.root / "runs" / "d.nnue").read_bytes(),
                         (self.root / "runs" / "s.nnue").read_bytes())
        self.assertEqual(read_header(self.root / "runs" / "d.nnue").version, 1)
        manifest = json.loads((self.root / "runs" / "d.manifest.json").read_text())
        self.assertNotIn("output_buckets", manifest["architecture"])

    def test_export_round_trip(self):
        header = read_header(self.network)
        self.assertEqual((header.version, header.output_buckets), (2, 8))
        self.assertEqual(header.payload_size, 2 * (
            2 * 64 + 2 * 40960 * 64 + 8 * (16 * 128 + 16 + 16 * 16 + 16 + 16 + 1)))
        manifest = verify_network_manifest(self.network, self.manifest)
        self.assertEqual(manifest["format"]["version"], 2)
        self.assertEqual(manifest["architecture"]["output_buckets"], 8)
        self.assertEqual(manifest["architecture"]["output_bucket_formula"],
                         OUTPUT_BUCKET_FORMULA)
        self.assertEqual(manifest["architecture"]["layers"], [128, 16, 16, 1])
        model, architecture, _ = _make_model(self.checkpoint)
        self.assertEqual(architecture, (40960, 64, 16))
        self.assertEqual(model.output_buckets, 8)
        _, values = read_weight_file(self.network)
        boards = random_boards(20, seed=2) + endgame_boards(20, seed=8)
        with torch.no_grad():
            for board in boards:
                white, black = feature_indices(board)
                checkpoint_score = float(model([white], [black], board.turn).item()) * 100.0
                self.assertAlmostEqual(evaluate_exported(header, values, board),
                                       checkpoint_score, delta=1.0)
        # A manifest that drops the bucket record no longer verifies.
        tampered = json.loads(self.manifest.read_text())
        del tampered["architecture"]["output_buckets"]
        path = self.root / "runs" / "tampered.manifest.json"
        path.write_text(json.dumps(tampered))
        with self.assertRaisesRegex(ValueError, "output buckets"):
            verify_network_manifest(self.network, path)

    def test_cpp_helpers_match_export(self):
        model, _, _ = _make_model(self.checkpoint)
        header = self._assert_export_matches_cpp(model, self.network, output_scale=100.0,
                                                 checkpoint_tolerance=1.0)
        self.assertEqual(header.output_buckets, 8)

    def write_challenge(self, directory, parents):
        directory.mkdir(parents=True, exist_ok=True)
        from training.nnue.parity import _sha256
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
        digest = _sha256(labels)
        (directory / "challenge.dataset.manifest.json").write_text(json.dumps({
            "kind": "nnue-held-out-continuation-challenge", "input_sha256": digest,
            "excluded_from_training_and_checkpoint_selection": True}))
        (directory / "challenge-descendants.label-manifest.json").write_text(
            json.dumps({"output_sha256": digest}))
        return labels

    def test_parity_passes_for_v2_candidate(self):
        integration = _binary("NNUE_EXPORT_INTEGRATION_TEST", "nnue_export_integration_test")
        transition = _binary("NNUE_TRANSITION_TEST", "nnue_transition_test")
        parents = [board for board in random_boards(40, seed=11) if board.ply() >= 20
                   and not board.is_game_over()][:20]
        labels = self.write_challenge(self.root / "challenge", parents)
        report_path = self.root / "runs" / "b8-parity.json"
        report = run_parity(self.checkpoint, self.network, self.manifest, integration,
                            transition, report_path, heldout_labels=labels)
        self.assertEqual(report["failures"], [])
        self.assertEqual(report["status"], "passed", json.dumps(
            {key: report.get(key) for key in ("integration", "transition", "build")})[:4000])
        self.assertTrue(report["required_coverage_satisfied"])
        self.assertEqual(report["candidate"]["architecture"]["output_buckets"], 8)
        self.assertEqual(report["quantization"]["status"], "passed")
        verify_parity_report(report_path, self.manifest, integration_binary=integration,
                             transition_binary=transition, require_optimized=False)


if __name__ == "__main__":
    unittest.main()
