"""NNUE weight format v3: HalfKAv2_hm features, model, export, integer reference, parity.

The real C++ parity test needs ``NNUE_V3_EVAL`` (the ``nnue_v3_eval`` helper);
it is skipped when the variable is unset. ``NNUE_V3_WRITE_RANDOM``
(``nnue_v3_write_random``) adds C++-written random networks and
``NNUE_V3_NETWORK`` a trained network. The parity logic itself is tested
with a Python stand-in helper.
"""

import contextlib
import hashlib
import io
import json
import math
import os
import random
import stat
import struct
import subprocess
import sys
import tempfile
import unittest
import unittest.mock
import zlib
from pathlib import Path

import chess
import numpy as np
import torch

from training.generate_positions import _provenance, generate_shard
from training.nnue.export import _v3_float_tensors, export_checkpoint
from training.nnue.features_v3 import (HALFKA_FEATURE_COUNT, halfka_bags,
                                       halfka_feature_indices)
from training.nnue.format_v3 import (accumulator_bound, encode_v3, payload_size,
                                     quantize_network, random_network, read_v3,
                                     round_half_away, write_random_v3, write_v3)
from training.nnue.model import model_from_config
from training.nnue.model_v3 import (DENSE_WEIGHT_CLAMP, FOLDED_TRANSFORMER_CLAMP, NnueModelV3,
                                    TRANSFORMER_CLAMP, exact_square_shift, fold_factorizer,
                                    round_half_away_scaled_float32)
from training.nnue.model_v3 import round_half_away as torch_round_half_away
from training.nnue.network_manifest import verify_network_manifest
from training.nnue.packed import PackedDataset, build_packed
from training.nnue import parity_v3
from training.nnue.parity import _canonical_hash, _current_runtime_sources
from training.nnue.parity_v3 import (build_gate_report, float_integer_agreement,
                                     parity_positions, parse_helper_output, run_v3_parity,
                                     verify_v3_parity_report)
from training.nnue.train_packed import train_packed
from training.nnue.v3_reference import V3Reference, boards_from_fens
from training.tests.test_output_buckets import endgame_boards, packed_boards
from training.tests.test_packed import random_boards
from training.tests.test_position_data import CONFIG, FakeEngine, FakeTeacher

REPO = Path(__file__).resolve().parents[2]


def king_boards(count, seed=11):
    """Random legal-ish boards with kings on every square for both colors."""
    rng = random.Random(seed)
    boards = []
    squares = list(range(64))
    while len(boards) < count:
        board = chess.Board(None)
        white_king = squares[len(boards) % 64]
        black_king = rng.choice([s for s in squares if chess.square_distance(s, white_king) > 1])
        board.set_piece_at(white_king, chess.Piece(chess.KING, chess.WHITE))
        board.set_piece_at(black_king, chess.Piece(chess.KING, chess.BLACK))
        free = [s for s in squares if s not in (white_king, black_king)]
        for square in rng.sample(free, rng.randrange(0, 31)):
            piece_type = rng.randrange(1, 6)
            if piece_type == chess.PAWN and chess.square_rank(square) in (0, 7):
                continue
            board.set_piece_at(square, chess.Piece(piece_type, rng.random() < 0.5))
        board.turn = rng.random() < 0.5
        boards.append(board)
    return boards


def side_tensor(boards):
    return torch.tensor([board.turn for board in boards])


def model_inputs(boards):
    white, black, offsets = halfka_bags(packed_boards(boards))
    return (torch.from_numpy(white), torch.from_numpy(black), torch.from_numpy(offsets),
            side_tensor(boards))


def randomize(model, seed=0, scale=1.0, dense_spread=1.0):
    """Spread the weights so the clamps and buckets matter (within the clamp ranges)."""
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        model.transformer.weight.copy_(
            (torch.rand(model.transformer.weight.shape, generator=generator) - 0.5) * 0.12 * scale)
        model.bias.copy_(torch.rand(model.bias.shape, generator=generator) * 0.9)
        if model.factor_transformer is not None:
            model.factor_transformer.weight.copy_(
                (torch.rand(model.factor_transformer.weight.shape, generator=generator) - 0.5)
                * 0.1)
        for layer, spread in ((model.fc0, 0.3), (model.fc1, dense_spread),
                              (model.fc2, dense_spread)):
            layer.weight.copy_((torch.rand(layer.weight.shape, generator=generator) - 0.5)
                               * 2 * spread)
            layer.bias.copy_((torch.rand(layer.bias.shape, generator=generator) - 0.5) * 0.6)
    return model


def float_reference(model, board):
    """Straight-line float64 evaluation of one python-chess board from the spec."""
    state = fold_factorizer({key: value.detach().double()
                             for key, value in model.state_dict().items()})
    width, buckets = model.accumulator_size, model.output_buckets
    half = width // 2
    white, black = halfka_feature_indices(board)

    def pairwise(indices):
        acc = state["bias"] + state["transformer.weight"][indices].sum(dim=0)
        clipped = acc.clamp(0, 1)
        return clipped[:half] * clipped[half:] * 127 / 128

    first, second = (white, black) if board.turn else (black, white)
    x = torch.cat((pairwise(first), pairwise(second)))
    bucket = min(buckets - 1, (len(white) - 2 + 1) * buckets // 32)
    h = state["fc0.weight"][16 * bucket:16 * bucket + 16] @ x + state["fc0.bias"][
        16 * bucket:16 * bucket + 16]
    clipped = h[:15].clamp(0, 1)
    z = torch.cat((clipped ** 2 * 127 / 128, clipped))
    g = (state["fc1.weight"][32 * bucket:32 * bucket + 32] @ z
         + state["fc1.bias"][32 * bucket:32 * bucket + 32]).clamp(0, 1)
    return float(state["fc2.weight"][bucket] @ g + state["fc2.bias"][bucket] + h[15])


def scalar_integer_reference(network, board):
    """Pure-Python integer evaluation of spec section 5 (independent of NumPy)."""
    width = network["ft_bias"].shape[0]
    buckets = network["fc2_bias"].shape[0]
    half = width // 2
    white, black = halfka_feature_indices(board)

    def pairwise(indices):
        acc = [int(value) for value in network["ft_bias"]]
        for index in indices:
            row = network["ft_weight"][index]
            for j in range(width):
                acc[j] += int(row[j])
        assert all(-32768 <= value <= 32767 for value in acc)
        clip = [min(max(value, 0), 127) for value in acc]
        return [(clip[i] * clip[i + half]) >> 7 for i in range(half)]

    first, second = (white, black) if board.turn else (black, white)
    x = pairwise(first) + pairwise(second)
    bucket = min(buckets - 1, (len(white) - 2 + 1) * buckets // 32)
    h = [int(network["fc0_bias"][bucket][k])
         + sum(int(w) * v for w, v in zip(network["fc0_weight"][bucket][k], x))
         for k in range(16)]
    z = ([(min(max(value, 0), 8128) ** 2) >> 19 for value in h[:15]]
         + [min(max(value >> 6, 0), 127) for value in h[:15]])
    g = [min(max((int(network["fc1_bias"][bucket][m])
                  + sum(int(w) * v for w, v in zip(network["fc1_weight"][bucket][m], z))) >> 6,
                 0), 127) for m in range(32)]
    return (int(network["fc2_bias"][bucket][0])
            + sum(int(w) * v for w, v in zip(network["fc2_weight"][bucket][0], g)) + h[15])


class HalfKaFeatureTest(unittest.TestCase):
    def test_bags_match_reference_on_many_positions(self):
        boards = random_boards(300, seed=21) + endgame_boards(100, seed=4) + king_boards(256)
        white, black, offsets = halfka_bags(packed_boards(boards))
        ends = [*offsets[1:], len(white)]
        white_king_files, black_king_files = set(), set()
        for row, board in enumerate(boards):
            expected_white, expected_black = halfka_feature_indices(board)
            span = slice(offsets[row], ends[row])
            self.assertEqual(sorted(white[span].tolist()), expected_white)
            self.assertEqual(sorted(black[span].tolist()), expected_black)
            self.assertEqual(len(expected_white), len(board.piece_map()))
            self.assertLessEqual(len(expected_white), 32)
            white_king_files.add(chess.square_file(board.king(chess.WHITE)))
            black_king_files.add(chess.square_file(board.king(chess.BLACK)))
        self.assertEqual(white_king_files, set(range(8)))
        self.assertEqual(black_king_files, set(range(8)))
        for indices in (white, black):
            self.assertGreaterEqual(indices.min(), 0)
            self.assertLess(indices.max(), HALFKA_FEATURE_COUNT)
        # Every king bucket and every plane is reached.
        self.assertEqual(set((np.concatenate((white, black)) // 704).tolist()), set(range(32)))
        self.assertEqual(set((np.concatenate((white, black)) % 704 // 64).tolist()),
                         set(range(11)))

    def test_start_position_indices(self):
        white, black = halfka_feature_indices(chess.Board())
        # White king e1: oriented 4, mirrored (file >= 4) to d1, bucket 3.
        # Pawn a2 (8) mirrors to h2 (15); the white king itself is plane 10 on d1 (3).
        self.assertIn(3 * 704 + 0 * 64 + 15, white)
        self.assertIn(3 * 704 + 10 * 64 + 3, white)
        # Black queen d8 (59) is plane 4 + 5 = 9 for white, at 59 ^ 7 = 60.
        self.assertIn(3 * 704 + 9 * 64 + 60, white)
        # The start position is color-symmetric: both perspectives see the same set.
        self.assertEqual(white, black)

    def test_horizontal_mirror_and_color_flip_invariance(self):
        for board in random_boards(80, seed=5) + king_boards(64, seed=3):
            white, black = halfka_feature_indices(board)
            mirrored = board.transform(chess.flip_horizontal)
            self.assertEqual(halfka_feature_indices(mirrored), (white, black))
            flipped = board.mirror()
            self.assertEqual(halfka_feature_indices(flipped), (black, white))

    def test_bad_boards_are_rejected(self):
        board = np.zeros((1, 64), dtype=np.uint8)
        board[0, 4] = 6
        with self.assertRaisesRegex(ValueError, "king"):
            halfka_bags(board)
        board[0, 60] = 12
        board[0, 10] = 13
        with self.assertRaisesRegex(ValueError, "codes"):
            halfka_bags(board)


class ModelV3Test(unittest.TestCase):
    def test_forward_matches_spec_reference(self):
        boards = random_boards(40, seed=8) + endgame_boards(30, seed=2) + king_boards(30)
        for buckets, factorizer in ((1, False), (8, True), (3, False)):
            torch.manual_seed(0)
            model = randomize(NnueModelV3(32, output_buckets=buckets, factorizer=factorizer))
            with torch.no_grad():
                actual = model.forward_bags(*model_inputs(boards)).flatten()
            expected = torch.tensor([float_reference(model, board) for board in boards])
            torch.testing.assert_close(actual.double(), expected.double(), rtol=1e-5,
                                       atol=1e-5)
            self.assertGreater(float(expected.std()), 0.05)

    def test_initialisation_and_config_round_trip(self):
        torch.manual_seed(0)
        config = {"architecture": "halfka_v3", "feature_count": HALFKA_FEATURE_COUNT,
                  "accumulator_size": 64, "hidden_size": 32, "output_buckets": 8,
                  "factorizer": True}
        model = model_from_config(config)
        self.assertIsInstance(model, NnueModelV3)
        self.assertTrue(torch.all(model.bias == 0.5))
        self.assertLessEqual(float(model.transformer.weight.abs().max()), 0.01)
        self.assertEqual(model.fc0.weight.shape, (128, 64))
        self.assertEqual(model.fc1.weight.shape, (256, 30))
        self.assertEqual(model.fc2.weight.shape, (8, 32))
        # Both pairwise halves start inside (0, 1), so every product gets gradient.
        inputs = model_inputs(random_boards(8))
        acc = model.accumulate(inputs[0], inputs[2])
        self.assertTrue(torch.all((acc > 0) & (acc < 1)))
        for bad in ({"hidden_size": 16}, {"accumulator_size": 33},
                    {"accumulator_size": 2048}, {"architecture": "halfka_v4"}):
            with self.assertRaises(ValueError):
                model_from_config({**config, **bad})

    def test_clamp_weights(self):
        model = NnueModelV3(16, output_buckets=2, factorizer=True)
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.fill_(5.0)
        model.clamp_weights()
        self.assertEqual(float(model.transformer.weight.max()), TRANSFORMER_CLAMP)
        self.assertEqual(float(model.bias.max()), TRANSFORMER_CLAMP)
        self.assertEqual(float(model.factor_transformer.weight.max()), TRANSFORMER_CLAMP)
        for layer in (model.fc0, model.fc1, model.fc2):
            self.assertEqual(float(layer.weight.max()), DENSE_WEIGHT_CLAMP)
            self.assertEqual(float(layer.bias.max()), 5.0)

    def test_factorizer_fold_is_exact(self):
        boards = random_boards(50, seed=13)
        torch.manual_seed(1)
        model = randomize(NnueModelV3(32, output_buckets=8, factorizer=True))
        folded_model = NnueModelV3(32, output_buckets=8)
        folded_model.load_state_dict(fold_factorizer(model.state_dict()))
        inputs = model_inputs(boards)
        with torch.no_grad():
            torch.testing.assert_close(folded_model.forward_bags(*inputs),
                                       model.forward_bags(*inputs), rtol=1e-6, atol=1e-6)

    @unittest.skipUnless(torch.backends.mps.is_available(), "mps is not available")
    def test_mps_forward_and_backward_match_cpu(self):
        boards = random_boards(64, seed=17)
        torch.manual_seed(2)
        model = randomize(NnueModelV3(64, output_buckets=8, factorizer=True))
        inputs = model_inputs(boards)
        cpu = model.forward_bags(*inputs)
        cpu.sum().backward()
        cpu_grad = model.transformer.weight.grad.clone()
        model.zero_grad()
        mps_model = model.to("mps")
        mps = mps_model.forward_bags(*(value.to("mps") for value in inputs))
        mps.sum().backward()
        torch.testing.assert_close(mps.cpu(), cpu, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(mps_model.transformer.weight.grad.cpu(), cpu_grad,
                                   rtol=1e-4, atol=1e-5)
        mps_model.clamp_weights()


class FormatV3Test(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)

    def tearDown(self):
        self.directory.cleanup()

    def test_round_half_away_from_zero(self):
        self.assertEqual(round_half_away([0.5, 1.5, 2.5, -0.5, -1.5, 0.49, -0.51]).tolist(),
                         [1, 2, 3, -1, -2, 0, -1])

    def test_header_payload_and_round_trip(self):
        network = random_network(4, 32, 8)
        path = self.root / "r.nnue"
        header = write_v3(path, network, output_scale=100.0)
        data = path.read_bytes()
        self.assertEqual(data[:8], b"CHNNUE01")
        fields = struct.unpack("<HHIIHHBBHfffQI", data[8:52])
        self.assertEqual(fields, (3, 64, 2, 22528, 32, 32, 16, 8, 8, 127.0, 64.0, 100.0,
                                  payload_size(32, 8), zlib.crc32(data[64:])))
        self.assertEqual(data[52:64], bytes(12))
        self.assertEqual(len(data), 64 + 2 * 32 * 22529 + 8 * (64 + 16 * 32 + 128 + 960 + 4 + 32))
        self.assertEqual(header.payload_crc32, zlib.crc32(data[64:]))
        # Payload order: ft_bias, ft_weight, then bucket 0's fc0_bias first.
        self.assertEqual(np.frombuffer(data[64:128], "<i2").tolist(),
                         network["ft_bias"].tolist())
        start = 64 + 2 * 32 * 22529
        self.assertEqual(np.frombuffer(data[start:start + 64], "<i4").tolist(),
                         network["fc0_bias"][0].tolist())
        _, loaded = read_v3(path)
        for name, value in network.items():
            np.testing.assert_array_equal(loaded[name], value, name)
        corrupt = bytearray(data)
        corrupt[200] ^= 1
        (self.root / "bad.nnue").write_bytes(bytes(corrupt))
        with self.assertRaisesRegex(ValueError, "checksum"):
            read_v3(self.root / "bad.nnue")
        (self.root / "short.nnue").write_bytes(data[:-1])
        with self.assertRaisesRegex(ValueError, "payload size"):
            read_v3(self.root / "short.nnue")

    def test_quantization_and_overflow_check(self):
        shapes = {"ft_bias": (16,), "ft_weight": (HALFKA_FEATURE_COUNT, 16),
                  "fc0_bias": (1, 16), "fc0_weight": (1, 16, 16), "fc1_bias": (1, 32),
                  "fc1_weight": (1, 32, 30), "fc2_bias": (1, 1), "fc2_weight": (1, 1, 32)}
        floats = {name: np.zeros(shape, dtype=np.float32) for name, shape in shapes.items()}
        floats["ft_weight"][:40, 3] = 4.0  # A folded row at its bound.
        floats["ft_bias"][3] = -2.0
        floats["fc0_weight"][0, 0, 0] = 2.5  # Above the int8 range: clamped.
        floats["fc0_weight"][0, 0, 1] = -1.0 / 128  # -0.5 rounds away from zero.
        floats["fc1_bias"][0, 0] = 0.5
        quantized = quantize_network(floats)
        self.assertEqual(int(quantized["ft_weight"][0, 3]), 508)
        self.assertEqual(int(accumulator_bound(quantized["ft_bias"],
                                               quantized["ft_weight"])[3]), 254 + 32 * 508)
        self.assertEqual(int(quantized["fc0_weight"][0, 0, 0]), 127)
        self.assertEqual(int(quantized["fc0_weight"][0, 0, 1]), -1)
        self.assertEqual(int(quantized["fc1_bias"][0, 0]), 4064)
        self.assertEqual(quantized["fc1_bias"].dtype, np.int32)
        floats["fc1_bias"][0, 1] = 40000.0  # 40000 * 8128 > 2^28.
        with self.assertRaisesRegex(ValueError, "fc1_bias"):
            quantize_network(floats)
        floats["fc1_bias"][0, 1] = 0.0
        floats["ft_weight"][:40, 5] = 9.0  # 32 * 1143 > 32767.
        with self.assertRaisesRegex(ValueError, "overflow int16"):
            quantize_network(floats)
        floats["ft_weight"][:40, 5] = 300.0
        with self.assertRaisesRegex(ValueError, "does not fit"):
            quantize_network(floats)

    def test_integer_reference_matches_scalar_spec(self):
        boards = random_boards(40, seed=31) + endgame_boards(20, seed=9) + king_boards(20)
        for seed, width, buckets in ((1, 32, 8), (2, 16, 1), (3, 64, 3)):
            path = self.root / f"r{seed}.nnue"
            write_random_v3(path, seed, width, buckets)
            _, network = read_v3(path)
            reference = V3Reference(path)
            out, runtime = reference.evaluate(packed_boards(boards),
                                              [board.turn for board in boards])
            expected = [scalar_integer_reference(network, board) for board in boards]
            self.assertEqual(out.tolist(), expected)
            np.testing.assert_array_equal(
                runtime, (np.array(expected, np.float32) / np.float32(8128)
                          * np.float32(100.0)))
            self.assertGreater(len(set(expected)), len(boards) // 2)

    def test_quantized_model_tracks_float_model(self):
        boards = random_boards(200, seed=41) + endgame_boards(50, seed=1)
        torch.manual_seed(3)
        model = randomize(NnueModelV3(64, output_buckets=8, factorizer=True), scale=0.5,
                          dense_spread=0.3)
        state = fold_factorizer(model.state_dict())
        floats = {
            "ft_bias": state["bias"].numpy(), "ft_weight": state["transformer.weight"].numpy(),
            "fc0_bias": state["fc0.bias"].reshape(8, 16).numpy(),
            "fc0_weight": state["fc0.weight"].reshape(8, 16, 64).numpy(),
            "fc1_bias": state["fc1.bias"].reshape(8, 32).numpy(),
            "fc1_weight": state["fc1.weight"].reshape(8, 32, 30).numpy(),
            "fc2_bias": state["fc2.bias"].reshape(8, 1).numpy(),
            "fc2_weight": state["fc2.weight"].reshape(8, 1, 32).numpy()}
        path = self.root / "q.nnue"
        write_v3(path, quantize_network(floats), output_scale=100.0)
        _, runtime = V3Reference(path).evaluate(packed_boards(boards),
                                                [board.turn for board in boards])
        with torch.no_grad():
            expected = model.forward_bags(*model_inputs(boards)).flatten().numpy() * 100.0
        error = np.abs(runtime - expected)
        # Weight rounding and the truncating shifts of the integer path cost
        # about 3% of the typical score here (fc weights up to +-0.3).
        self.assertGreater(float(np.abs(expected).mean()), 30.0)
        self.assertLess(float(error.mean()), 0.05 * float(np.abs(expected).mean()))
        self.assertLess(float(error.max()), 10.0)


def quantized_copy(model):
    """A factorizer-free quantization-aware copy of ``model`` (factorizer folded)."""
    copy = NnueModelV3(model.accumulator_size, output_buckets=model.output_buckets)
    copy.load_state_dict(fold_factorizer(model.state_dict()))
    return copy.set_quantization_aware(True)


def export_state(model, path):
    config = {"accumulator_size": model.accumulator_size,
              "output_buckets": model.output_buckets,
              "feature_count": HALFKA_FEATURE_COUNT, "hidden_size": 32}
    write_v3(path, quantize_network(_v3_float_tensors(fold_factorizer(model.state_dict()),
                                                      config)), output_scale=100.0)


class QuantizationAwareTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.root = Path(self.directory.name)

    def tearDown(self):
        self.directory.cleanup()

    def test_quantized_forward_equals_integer_reference(self):
        # Many-piece (random_boards), few-piece (endgames) and king-sweep boards
        # cover all eight buckets; two weight spreads exercise every clamp.
        boards = (random_boards(200, seed=4) + endgame_boards(100, seed=2)
                  + king_boards(100, seed=5))
        for seed, scale, spread in ((5, 0.5, 0.3), (6, 1.0, 1.0)):
            model = quantized_copy(randomize(
                NnueModelV3(32, output_buckets=8, factorizer=True), seed=seed, scale=scale,
                dense_spread=spread))
            path = self.root / f"q{seed}.nnue"
            export_state(model, path)
            out, _ = V3Reference(path).evaluate(packed_boards(boards),
                                                [board.turn for board in boards])
            with torch.no_grad():
                y = model.forward_bags(*model_inputs(boards)).flatten().double().numpy()
            scaled = y * 8128
            self.assertLess(float(np.abs(scaled - np.round(scaled)).max()), 0.01)
            np.testing.assert_array_equal(np.round(scaled).astype(np.int64), out)
            self.assertGreater(len(set(out.tolist())), len(boards) // 2)

    def test_gradients_flow_through_rounding(self):
        boards = random_boards(64, seed=8) + endgame_boards(32, seed=3)
        model = quantized_copy(randomize(NnueModelV3(32, output_buckets=8, factorizer=True),
                                         seed=2, scale=0.5, dense_spread=0.3))
        targets = torch.linspace(-0.5, 0.5, len(boards))
        loss = ((model.forward_bags(*model_inputs(boards)).flatten() - targets) ** 2).mean()
        loss.backward()
        for name in ("transformer.weight", "bias", "fc0.weight", "fc0.bias", "fc1.weight",
                     "fc2.weight"):
            gradient = dict(model.named_parameters())[name].grad
            self.assertIsNotNone(gradient, name)
            self.assertGreater(float(gradient.abs().sum()), 0.0, name)

    def test_helpers_match_the_exporter(self):
        values = torch.tensor([0.5, 1.5, 2.5, -0.5, -1.5, 0.49, -0.51, 3.0, -126.5])
        self.assertEqual(torch_round_half_away(values).tolist(),
                         round_half_away(values.numpy()).tolist())
        weights = torch.randn(10_000, generator=torch.Generator().manual_seed(1)) * 0.05
        for scale in (127.0, 64.0, 8128.0):
            self.assertEqual(
                torch_round_half_away(weights.double() * scale).float().tolist(),
                round_half_away(weights.numpy().astype(np.float64) * scale).tolist())
        # The float32-only path (used on mps) agrees exactly, including at and
        # next to every half step.
        near_ties = []
        for scale in (127.0, 8128.0):
            halves = torch.arange(-600, 600, dtype=torch.float64) + 0.5
            base = (halves / scale).float()
            near_ties.append((scale, torch.cat((
                base, torch.nextafter(base, torch.full_like(base, 10.0)),
                torch.nextafter(base, torch.full_like(base, -10.0)), weights * 40))))
        near_ties.append((64.0, weights * 40))
        for scale, sample in near_ties:
            expected = round_half_away(sample.numpy().astype(np.float64) * scale)
            self.assertEqual(round_half_away_scaled_float32(sample, scale).tolist(),
                             expected.tolist(), scale)
        m = torch.arange(0, 8129, dtype=torch.float32)
        expected = (torch.arange(0, 8129, dtype=torch.int64) ** 2) >> 19
        self.assertTrue(torch.equal(exact_square_shift(m).to(torch.int64), expected))

    def test_factorizer_must_be_folded_and_config_round_trip(self):
        with self.assertRaisesRegex(ValueError, "fold"):
            NnueModelV3(32, factorizer=True).set_quantization_aware(True)
        config = {"architecture": "halfka_v3", "feature_count": HALFKA_FEATURE_COUNT,
                  "accumulator_size": 32, "hidden_size": 32, "output_buckets": 8,
                  "quantization_aware": True, "factorizer_folded": True}
        model = model_from_config(config)
        self.assertTrue(model.quantization_aware)
        self.assertEqual(model.transformer_clamp, FOLDED_TRANSFORMER_CLAMP)
        self.assertFalse(model_from_config(dict(config, quantization_aware=False))
                         .quantization_aware)

    @unittest.skipUnless(torch.backends.mps.is_available(), "mps is not available")
    def test_mps_quantized_forward_matches_cpu(self):
        boards = random_boards(100, seed=9) + endgame_boards(50, seed=4)
        model = quantized_copy(randomize(NnueModelV3(32, output_buckets=8, factorizer=True),
                                         seed=3, scale=0.5, dense_spread=0.3))
        inputs = model_inputs(boards)
        with torch.no_grad():
            cpu = model.forward_bags(*inputs).flatten()
            mps = model.to("mps").forward_bags(*(value.to("mps") for value in inputs))
        self.assertTrue(torch.equal(cpu, mps.flatten().cpu()))


class TrainExportV3Test(unittest.TestCase):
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

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def train(self, name, **options):
        settings = dict(epochs=1, batch_size=32, accumulator_size=32, seed=3,
                        architecture="halfka_v3", output_buckets=8, factorizer=True,
                        weight_decay=0.5, train_sample_rows=50, learning_rate=0.01)
        settings.update(options)
        return train_packed(self.packed, self.root / name, **settings)

    def test_training_exports_v3_and_matches_reference(self):
        report = self.train("v3.pt", epochs=2)
        self.assertEqual(len(report["history"]), 2)
        saved = torch.load(self.root / "v3.pt", map_location="cpu", weights_only=False)
        config = saved["config"]
        self.assertEqual(config["architecture"], "halfka_v3")
        self.assertEqual(config["feature_count"], HALFKA_FEATURE_COUNT)
        state = saved["model_state_dict"]
        self.assertLessEqual(float(state["transformer.weight"].abs().max()), TRANSFORMER_CLAMP)
        self.assertFalse(torch.all(state["bias"] == 0.5))
        self.assertIn("factor_transformer.weight", state)

        # Spread the trained weights so the export comparison is not trivial.
        model = model_from_config(config)
        model.load_state_dict(state)
        randomize(model, seed=7, scale=0.5, dense_spread=0.3)
        saved["model_state_dict"] = model.state_dict()
        torch.save(saved, self.root / "v3-spread.pt")
        for name in ("v3", "v3-spread"):
            export_checkpoint(self.root / f"{name}.pt", self.root / f"{name}.nnue",
                              self.root / f"{name}.manifest.json", output_scale=100.0)
            manifest = verify_network_manifest(self.root / f"{name}.nnue",
                                               self.root / f"{name}.manifest.json")
            self.assertEqual(manifest["format"]["version"], 3)
            self.assertEqual(manifest["format"]["quantization_bits"],
                             {"transformer": 16, "dense": 8})
            self.assertEqual(manifest["feature_layout_id"], 2)
            self.assertEqual(manifest["architecture"]["output_buckets"], 8)
            self.assertEqual(manifest["architecture"]["layers"], [32, 16, 30, 32, 1])
            boards = packed_boards(random_boards(150, seed=19) + endgame_boards(50, seed=6))
            side = np.arange(len(boards)) % 2 == 0
            agreement = float_integer_agreement(self.root / f"{name}.pt",
                                                self.root / f"{name}.nnue", boards, side)
            self.assertLess(agreement["mean_abs_difference"],
                            max(0.5, 0.05 * agreement["float_runtime_mean_abs"]), name)
            self.assertLess(agreement["max_abs_difference"], 10.0, name)
        self.assertGreater(agreement["float_runtime_mean_abs"], 20.0)
        with self.assertRaisesRegex(ValueError, "fixed"):
            export_checkpoint(self.root / "v3.pt", self.root / "x.nnue",
                              self.root / "x.manifest.json", transformer_scale=0.0001,
                              dense_scale=0.0001, output_scale=100.0)

    def test_export_refuses_overflowing_network(self):
        self.train("big.pt")
        saved = torch.load(self.root / "big.pt", map_location="cpu", weights_only=False)
        saved["model_state_dict"]["transformer.weight"][:, 0] = 9.0
        torch.save(saved, self.root / "big-bad.pt")
        with self.assertRaisesRegex(ValueError, "overflow int16"):
            export_checkpoint(self.root / "big-bad.pt", self.root / "big-bad.nnue",
                              self.root / "big-bad.manifest.json", output_scale=100.0)
        self.assertFalse((self.root / "big-bad.nnue").exists())

    def test_halfkp_default_is_unchanged(self):
        report = train_packed(self.packed, self.root / "kp.pt", epochs=1, batch_size=32,
                              accumulator_size=8, hidden_size=4, seed=3, allow_fixture=True,
                              train_sample_rows=50)
        saved = torch.load(self.root / "kp.pt", map_location="cpu", weights_only=False)
        self.assertNotIn("architecture", saved["config"])
        self.assertEqual(saved["config"]["feature_count"], 40960)
        self.assertEqual(len(report["history"]), 1)
        with self.assertRaisesRegex(ValueError, "hidden_size"):
            self.train("bad.pt", hidden_size=16)
        with self.assertRaisesRegex(ValueError, "architecture"):
            self.train("bad.pt", architecture="halfkx")

    def test_quantization_aware_fine_tuning(self):
        self.train("qat-init.pt")
        report = self.train("qat.pt", init_checkpoint=self.root / "qat-init.pt",
                            quantization_aware=True, factorizer=False, learning_rate=0.001)
        saved = torch.load(self.root / "qat.pt", map_location="cpu", weights_only=False)
        config = saved["config"]
        self.assertTrue(config["quantization_aware"])
        self.assertTrue(config["factorizer_folded"])
        self.assertNotIn("factorizer", config)
        self.assertEqual(len(config["init_checkpoint_sha256"]), 64)
        self.assertNotIn("factor_transformer.weight", saved["model_state_dict"])
        self.assertIn("init_checkpoint", saved["metadata"]["run_record"]["inputs"])
        export_checkpoint(self.root / "qat.pt", self.root / "qat.nnue",
                          self.root / "qat.manifest.json", output_scale=100.0)
        verify_network_manifest(self.root / "qat.nnue", self.root / "qat.manifest.json")
        # The reported validation MSE is the exported integer network's MSE.
        rows = self.data.validation_index
        columns = self.data.rows(rows)
        _, runtime = V3Reference(self.root / "qat.nnue").evaluate(
            columns["board"], columns["side_to_move"].astype(bool))
        integer_mse = float(np.mean((runtime.astype(np.float64) / 100.0
                                     - columns["target"].astype(np.float64)) ** 2))
        self.assertAlmostEqual(report["validation"]["mse"], integer_mse, places=6)
        agreement = float_integer_agreement(self.root / "qat.pt", self.root / "qat.nnue",
                                            columns["board"],
                                            columns["side_to_move"].astype(bool))
        self.assertEqual(agreement["forward"], "quantized")
        self.assertLess(agreement["max_abs_difference"], 1e-3)

    def test_init_checkpoint_errors(self):
        self.train("init-a.pt")
        with self.assertRaisesRegex(ValueError, "accumulator_size 32 != 64"):
            self.train("init-b.pt", accumulator_size=64, init_checkpoint=self.root / "init-a.pt")
        with self.assertRaisesRegex(ValueError, "output_buckets 8 != 4"):
            self.train("init-b.pt", output_buckets=4, init_checkpoint=self.root / "init-a.pt")
        with self.assertRaisesRegex(ValueError, "factorizer"):
            self.train("init-b.pt", factorizer=False, init_checkpoint=self.root / "init-a.pt")
        with self.assertRaisesRegex(ValueError, "drop factorizer"):
            self.train("init-b.pt", quantization_aware=True)
        with self.assertRaisesRegex(ValueError, "halfka_v3"):
            train_packed(self.packed, self.root / "kp-q.pt", epochs=1, batch_size=32,
                         accumulator_size=8, hidden_size=4, allow_fixture=True,
                         quantization_aware=True)
        # A plain (non-QAT) continuation keeps the factorizer and loads the weights.
        self.train("init-c.pt", epochs=1, learning_rate=1e-9,
                   init_checkpoint=self.root / "init-a.pt")
        start = torch.load(self.root / "init-a.pt", map_location="cpu", weights_only=False)
        after = torch.load(self.root / "init-c.pt", map_location="cpu", weights_only=False)
        self.assertNotIn("quantization_aware", after["config"])
        self.assertTrue(torch.allclose(start["model_state_dict"]["fc0.weight"],
                                       after["model_state_dict"]["fc0.weight"], atol=1e-6))

    @unittest.skipUnless(torch.backends.mps.is_available(), "mps is not available")
    def test_mps_training(self):
        cpu = self.train("cpu.pt", epochs=2)
        mps = self.train("mps.pt", epochs=2, device="mps")
        for left, right in zip(cpu["history"], mps["history"]):
            self.assertAlmostEqual(left["validation"]["mse"], right["validation"]["mse"],
                                   places=3)
        saved = torch.load(self.root / "mps.pt", map_location="cpu", weights_only=False)
        self.assertEqual(saved["config"]["device"], "mps")
        self.assertLessEqual(float(saved["model_state_dict"]["fc1.weight"].abs().max()),
                             DENSE_WEIGHT_CLAMP)
        # Quantization-aware fine-tuning runs on mps too.
        report = self.train("mps-qat.pt", device="mps", init_checkpoint=self.root / "mps.pt",
                            quantization_aware=True, factorizer=False, learning_rate=0.001)
        self.assertTrue(math.isfinite(report["validation"]["mse"]))


FAKE_HELPER = """#!{python}
import sys
sys.path.insert(0, {repo!r})
from training.nnue.v3_reference import main
sys.exit(main(["eval", *sys.argv[1:]]))
"""

WRONG_HELPER = """#!{python}
import sys, io, contextlib
sys.path.insert(0, {repo!r})
from training.nnue.v3_reference import main
buffer = io.StringIO()
with contextlib.redirect_stdout(buffer):
    main(["eval", *sys.argv[1:]])
lines = buffer.getvalue().splitlines()
out, runtime = lines[5].split("\\t")
lines[5] = str(int(out) + 1) + "\\t" + runtime
print("\\n".join(lines))
"""


class ParityV3Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.root = Path(cls.directory.name)
        cls.network = cls.root / "random-32-8.nnue"
        write_random_v3(cls.network, 5, 32, 8)
        cls.helpers = {}
        for name, text in (("fake", FAKE_HELPER), ("wrong", WRONG_HELPER)):
            path = cls.root / f"{name}_v3_eval"
            path.write_text(text.format(python=sys.executable, repo=str(REPO)))
            path.chmod(path.stat().st_mode | stat.S_IXUSR)
            cls.helpers[name] = path

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def test_positions_cover_king_moves_and_mirror_crossings(self):
        fens, coverage = parity_positions(3000, seed=0)
        self.assertEqual(len(fens), 3000)
        for name in ("white_king_moves", "black_king_moves"):
            self.assertGreater(coverage[name], 200, name)
        for name in ("white_mirror_crossings", "black_mirror_crossings"):
            self.assertGreater(coverage[name], 40, name)
        boards, _ = boards_from_fens(fens)
        non_king = (boards != 0).sum(axis=1) - 2
        buckets = set(np.minimum(7, (non_king + 1) * 8 // 32).tolist())
        self.assertGreaterEqual(len(buckets), 6)

    def test_fake_helper_passes(self):
        report = run_v3_parity(self.helpers["fake"], self.network, positions=600)
        self.assertEqual(report["status"], "passed", report)
        self.assertEqual(report["out_mismatches"], 0)
        self.assertEqual(report["max_runtime_difference"], 0.0)
        self.assertEqual(report["output_buckets"], 8)

    def test_wrong_helper_fails(self):
        report = run_v3_parity(self.helpers["wrong"], self.network, positions=600)
        self.assertEqual(report["status"], "failed")
        self.assertEqual(report["out_mismatches"], 1)

    def test_output_parser(self):
        out, runtime = parse_helper_output("12\t0.147637796\n-3\t-0.0369094\n", 2)
        self.assertEqual(out.tolist(), [12, -3])
        for text in ("12\t1\n", "12 1\n13\t2\n", "x\t1\n13\t2\n", "1\tnan\n2\t3\n"):
            with self.assertRaises(ValueError):
                parse_helper_output(text, 2)

    @unittest.skipUnless(os.environ.get("NNUE_V3_EVAL"), "NNUE_V3_EVAL is not set")
    def test_cpp_helper_matches_reference(self):
        helper = Path(os.environ["NNUE_V3_EVAL"])
        for seed, width, buckets in ((5, 32, 8), (6, 16, 1), (7, 64, 3)):
            network = self.root / f"cpp-{seed}.nnue"
            write_random_v3(network, seed, width, buckets)
            report = run_v3_parity(helper, network, positions=3000, seed=seed)
            self.assertEqual(report["status"], "passed", report)
        writer = os.environ.get("NNUE_V3_WRITE_RANDOM")
        if writer:
            # A file written by the C++ side must load and match here too.
            for seed, width, buckets in ((11, 32, 8), (12, 64, 5)):
                network = self.root / f"cpp-written-{seed}.nnue"
                subprocess.run([writer, str(network), str(seed), str(width), str(buckets)],
                               check=True, capture_output=True, timeout=120)
                report = run_v3_parity(helper, network, positions=3000, seed=seed)
                self.assertEqual(report["status"], "passed", report)
        real = os.environ.get("NNUE_V3_NETWORK")
        if real:
            report = run_v3_parity(helper, Path(real), positions=3000)
            self.assertEqual(report["status"], "passed", report)


BUILD_INFO_HELPER = """#!{python}
import sys
sys.path.insert(0, {repo!r})
if sys.argv[1:] == ["--build-info"]:
    from training.nnue.parity import _current_runtime_sources
    sources = "".join(f"{{path}}:{{digest}};" for path, digest in
                      sorted(_current_runtime_sources().items()))
    rows = [("helper", "nnue_v3_eval", "id"), ("build_type", "Release", "build"),
            ("build_identity", "ab" * 32, "sha256"), ("compiler", "fake", "compiler"),
            ("runtime_sources", sources, "path:sha256;")]
    print("record_type\\tkey\\tvalue\\tunit\\tstatus\\tdetails")
    for key, value, unit in rows:
        print(f"metadata\\t{{key}}\\t{{value}}\\t{{unit}}\\tpass\\t")
    sys.exit(0)
from training.nnue.v3_reference import main
sys.exit(main(["eval", *sys.argv[1:]]))
"""


class V3GateParityTest(unittest.TestCase):
    """Gate-grade v3 parity reports and ``verify_v3_parity_report``."""

    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        root = cls.root = Path(cls.directory.name)
        config = dict(CONFIG, games_per_shard=6)
        provenance = _provenance(config)
        for index, white_cp in ((0, 1200), (1, 0)):
            generate_shard(FakeEngine(), FakeTeacher(white_cp), index, root / "a", config,
                           provenance)
        cls.packed = root / "packed"
        build_packed([root / "a"], cls.packed, validation_fraction=0.3, seed=0)
        settings = dict(epochs=1, batch_size=32, accumulator_size=32, seed=3,
                        architecture="halfka_v3", output_buckets=8, train_sample_rows=50)
        train_packed(cls.packed, root / "float.pt", factorizer=True, learning_rate=0.01,
                     **settings)
        train_packed(cls.packed, root / "qat.pt", init_checkpoint=root / "float.pt",
                     quantization_aware=True, factorizer=False, learning_rate=0.001, **settings)
        for name in ("float", "qat"):
            export_checkpoint(root / f"{name}.pt", root / f"{name}.nnue",
                              root / f"{name}.manifest.json", output_scale=100.0)
        cls.helper = root / "nnue_v3_eval"
        cls.helper.write_text(BUILD_INFO_HELPER.format(python=sys.executable, repo=str(REPO)))
        cls.helper.chmod(cls.helper.stat().st_mode | stat.S_IXUSR)
        cls.engine = root / "engine"
        cls.engine.write_bytes(b"engine build")
        cls.patch = unittest.mock.patch.object(parity_v3, "MIN_GATE_ROWS", 1)
        cls.patch.start()
        cls.reports = {name: build_gate_report(root / f"{name}.nnue", root / f"{name}.manifest.json",
                                               root / f"{name}.pt", cls.packed, cls.helper)
                       for name in ("float", "qat")}

    @classmethod
    def tearDownClass(cls):
        cls.patch.stop()
        cls.directory.cleanup()

    def write(self, report, name="report.json", rehash=True):
        report = json.loads(json.dumps(report))
        if rehash:
            report.pop("report_sha256", None)
            report["report_sha256"] = _canonical_hash(report)
        path = self.root / name
        path.write_text(json.dumps(report), encoding="utf-8")
        return path

    def verify(self, report, name="qat", rehash=True, **options):
        options.setdefault("require_optimized", False)
        return verify_v3_parity_report(self.write(report, rehash=rehash),
                                       self.root / f"{name}.manifest.json", **options)

    def tampered(self, name="qat", **changes):
        report = json.loads(json.dumps(self.reports[name]))
        for dotted, value in changes.items():
            *parents, key = dotted.split("__")
            target = report
            for parent in parents:
                target = target[parent]
            target[key] = value
        return report

    def with_engine(self, **activation):
        report = self.tampered()
        build = report["helper"]["build"]
        report["engine"] = {"path": str(self.engine.resolve()),
                            "sha256": hashlib.sha256(self.engine.read_bytes()).hexdigest(),
                            "activation": {"status": "confirmed", "evaluator": "nnue",
                                           "network_sha256": report["candidate"]["network"]["sha256"],
                                           "build_type": build["build_type"],
                                           "build_identity": build["build_identity"],
                                           **activation}}
        return report

    def test_passing_reports_verify(self):
        for name in ("float", "qat"):
            report = self.reports[name]
            self.assertEqual(report["status"], "passed", report["failures"])
            self.assertTrue(report["required_coverage_satisfied"])
            self.assertEqual(report["candidate"]["header"]["version"], 3)
            self.assertEqual(report["candidate"]["header"]["accumulator_size"], 32)
            self.assertEqual(report["candidate"]["header"]["output_buckets"], 8)
            self.assertEqual(report["float_vs_integer"]["forward"],
                             "quantized" if name == "qat" else "float")
            self.assertEqual(report["helper"]["build"]["build_identity"], "ab" * 32)
            self.assertTrue(report["helper"]["build"]["runtime_sources_current"])
            self.verify(report, name, helper_binary=self.helper)
        # With a tested engine of the same build; a byte-identical copy also verifies.
        copy = self.root / "engine-copy"
        copy.write_bytes(self.engine.read_bytes())
        self.verify(self.with_engine(), engine_binary=copy, require_optimized=True)

    def test_tampering_and_stale_evidence_are_rejected(self):
        cases = {
            "schema": (self.tampered(kind="nnue-candidate-parity"), "schema"),
            "version": (self.tampered(v3_parity_report_version=2), "schema"),
            "failed": (self.tampered(status="failed"), "failed"),
            "out mismatch": (self.tampered(parity__out_mismatches=1), "mismatches"),
            "first mismatch": (self.tampered(parity__first_mismatches=[{"fen": "x"}]),
                               "mismatches"),
            "coverage": (self.tampered(parity__coverage=None), "coverage"),
            "missing coverage": (self.tampered(parity__missing_coverage=["white_to_move"]),
                                 "coverage"),
            "few positions": (self.tampered(parity__positions=600), "too few positions"),
            "network hash": (self.tampered(candidate__network__sha256="0" * 64),
                             "candidate network identity is stale"),
            "checkpoint hash": (self.tampered(candidate__checkpoint__sha256="0" * 64),
                                "candidate checkpoint identity is stale"),
            "header version": (self.tampered(candidate__header__version=2), "header facts"),
            "header width": (self.tampered(candidate__header__accumulator_size=64),
                             "header facts"),
            "qat drift": (self.tampered(float_vs_integer__max_abs_difference=0.01),
                          "quantized forward differs"),
            "wrong forward": (self.tampered(float_vs_integer__forward="float"),
                              "wrong forward"),
            "qat flag": (self.tampered(candidate__quantization_aware=False), "misstates"),
            "tolerance": (self.tampered(tolerances__qat_max_abs_runtime_units=0.1),
                          "tolerances"),
            "helper hash": (self.tampered(helper__sha256="0" * 64), "helper identity is stale"),
            "helper sources": (self.tampered(helper__build__runtime_sources_sha256="0" * 64),
                               r"stale C\+\+ runtime sources"),
            "dataset": (self.tampered(dataset__manifest__sha256="0" * 64),
                        "dataset manifest identity is stale"),
            "code": (self.tampered(code={}), "code is stale"),
            "engine build": (self.with_engine(build_identity="cd" * 32), "different builds"),
            "engine network": (self.with_engine(network_sha256="0" * 64), "did not confirm"),
            "engine status": (self.with_engine(status="failed"), "did not confirm"),
        }
        for label, (report, message) in cases.items():
            with self.subTest(label), self.assertRaisesRegex(ValueError, message):
                self.verify(report)
        with self.assertRaisesRegex(ValueError, "digest"):
            self.verify(self.tampered(parity__out_mismatches=1), rehash=False)
        with self.assertRaisesRegex(ValueError, "float checkpoint drifts"):
            self.verify(self.tampered("float", float_vs_integer__mean_abs_difference=2.5),
                        "float")
        # The other candidate's manifest, a different helper or engine, and an
        # optimized-build requirement without a tested engine.
        with self.assertRaisesRegex(ValueError, "identity is stale or|path does not match"):
            self.verify(self.reports["qat"], "float")
        with self.assertRaisesRegex(ValueError, "does not match --v3-helper"):
            self.verify(self.reports["qat"], helper_binary=self.engine)
        with self.assertRaisesRegex(ValueError, "not the engine"):
            self.verify(self.with_engine(), engine_binary=self.helper)
        with self.assertRaisesRegex(ValueError, "no tested engine"):
            self.verify(self.reports["qat"], require_optimized=True)
        with self.assertRaisesRegex(ValueError, "optimized build"):
            self.verify(self.with_engine(build_type="Debug") | {
                "helper": self.tampered(helper__build__build_type="Debug")["helper"]},
                require_optimized=True)

    def test_non_v3_network_is_rejected(self):
        with unittest.mock.patch.object(parity_v3, "file_version", return_value=2), \
                self.assertRaisesRegex(ValueError, "version 3"):
            self.verify(self.reports["qat"])

    def test_wrong_checkpoint_fails_the_report(self):
        report = build_gate_report(self.root / "qat.nnue", self.root / "qat.manifest.json",
                                   self.root / "float.pt", self.packed, self.helper, positions=600)
        self.assertEqual(report["status"], "failed")
        self.assertIn("checkpoint does not match the candidate manifest", report["failures"])
        self.assertFalse(report["required_coverage_satisfied"])

    def test_command_line_writes_a_gate_report(self):
        output = self.root / "cli.json"
        with contextlib.redirect_stdout(io.StringIO()) as printed:
            code = parity_v3.main([str(self.root / "qat.nnue"), "--helper", str(self.helper),
                                   "--checkpoint", str(self.root / "qat.pt"),
                                   "--dataset", str(self.packed),
                                   "--manifest", str(self.root / "qat.manifest.json"),
                                   "--report", str(output)])
        self.assertEqual(json.loads(printed.getvalue())["status"], "passed")
        self.assertEqual(code, 0)
        verify_v3_parity_report(output, self.root / "qat.manifest.json",
                                require_optimized=False)


if __name__ == "__main__":
    unittest.main()
