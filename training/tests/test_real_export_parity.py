import hashlib
import json
import os
import random
import struct
import subprocess
import tempfile
import unittest
import zlib
from pathlib import Path

try:
    import chess
except ModuleNotFoundError:
    chess = None

try:
    import numpy
except ModuleNotFoundError:
    numpy = None

try:
    import torch
except ModuleNotFoundError:
    torch = None

from training.nnue.export import export_checkpoint
from training.nnue.format import read_weight_file, write_weight_file
from training.nnue.features import feature_indices
from training.nnue.parity import (
    INTEGRATION_HELPER, TRANSITION_HELPER, _helper_build, _integration_measurements,
    evaluate_exported, parse_helper_tsv,
)
from training.nnue.model import NnueModel


OUTPUT_SCALE = 100.0
TRANSFORMER_SCALE = 0.001
DENSE_SCALE = 0.001
# The float path still uses dequantized int16 weights: allow 1 runtime unit
# for weight quantization. The integer path also rounds the final score, so it
# gets one additional runtime unit of tolerance.
FLOAT_PARITY_TOLERANCE = 1.0
INTEGER_PARITY_TOLERANCE = 2.0


def _missing_dependencies():
    return [
        name
        for name, module in (("torch", torch), ("numpy", numpy), ("python-chess", chess))
        if module is None
    ]


def _positions():
    golden = [
        "startpos",
        "r1bqk2r/pppp1ppp/2n2n2/4p3/1b2P3/2N2N2/PPPP1PPP/R1BQKB1R w KQkq - 2 5",
        "8/2p5/3p4/3P4/4k3/8/4K3/8 b - - 0 1",
        "4k3/2p5/8/1P1p4/3P4/8/4K3/8 w - - 0 1",
    ]
    positions = [chess.Board() if fen == "startpos" else chess.Board(fen) for fen in golden]
    randomizer = random.Random(0x5EED5EED)
    for game in range(4):
        board = chess.Board()
        for _ in range(10 + game * 3):
            moves = list(board.legal_moves)
            if not moves or board.is_game_over():
                break
            board.push(moves[randomizer.randrange(len(moves))])
        positions.append(board)
    return positions


def _write_cases(path, network):
    header, values = read_weight_file(network)
    with path.open("w", encoding="utf-8") as output:
        for board in _positions():
            score = evaluate_exported(header, values, board)
            output.write(f"{score:.9f}\t{board.fen()}\n")


class RealExportParityTest(unittest.TestCase):
    def test_real_model_checkpoint_matches_cpp_float_and_integer_paths(self):
        missing = _missing_dependencies()
        if missing:
            self.fail(
                "REAL NNUE PARITY BLOCKED: missing dependencies: "
                + ", ".join(missing)
                + ". Install the training dependencies; this acceptance test is "
                "required and is intentionally not skipped."
            )

        binary = Path(
            os.environ.get(
                "NNUE_EXPORT_INTEGRATION_TEST",
                Path(__file__).resolve().parents[2]
                / "build"
                / "nnue_export_integration_test",
            )
        )
        self.assertTrue(
            binary.is_file(),
            "REAL NNUE PARITY BLOCKED: required C++ integration executable is "
            f"missing: {binary}",
        )

        torch.manual_seed(0x5EED5EED)
        model = NnueModel(accumulator_size=4, hidden_size=4)
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.uniform_(-0.08, 0.08)
        model.eval()

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "real-model.pt"
            network = root / "real-model.nnue"
            manifest = root / "real-model.manifest.json"
            cases = root / "real-model-cases.tsv"
            dataset_manifest = root / "dataset.manifest.json"
            dataset_manifest.write_text(
                '{"fixture":"deterministic real-model parity",'
                '"score_contract":{"target_scale":0.01}}\n',
                encoding="utf-8",
            )
            dataset_hash = hashlib.sha256(dataset_manifest.read_bytes()).hexdigest()
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "config": {"seed": 0x5EED5EED, "fixture": "parity",
                               "feature_count": 40960, "accumulator_size": 4,
                               "hidden_size": 4},
                    "dataset_manifest_sha256": dataset_hash,
                    "metadata": {
                        "parity_seed": 0x5EED5EED,
                        "model": "NnueModel",
                        "dataset_manifest": {
                            "path": dataset_manifest.name,
                            "sha256": dataset_hash,
                        },
                    },
                },
                checkpoint,
            )
            export_checkpoint(
                checkpoint,
                network,
                manifest,
                transformer_scale=TRANSFORMER_SCALE,
                dense_scale=DENSE_SCALE,
                output_scale=OUTPUT_SCALE,
            )
            _write_cases(cases, network)

            saved_manifest = json.loads(manifest.read_text(encoding="utf-8"))
            self.assertEqual(saved_manifest["architecture"]["accumulator_size"], 4)
            self.assertEqual(saved_manifest["architecture"]["hidden_size"], 4)
            self.assertEqual(saved_manifest["score_contract"]["output_scale"], OUTPUT_SCALE)
            result = subprocess.run(
                [
                    str(binary),
                    str(network),
                    str(cases),
                    str(FLOAT_PARITY_TOLERANCE),
                    str(INTEGER_PARITY_TOLERANCE),
                ],
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)

    def test_cpp_float_and_integer_paths_cover_supported_real_widths(self):
        missing = _missing_dependencies()
        if missing:
            self.fail("REAL NNUE WIDTH PARITY BLOCKED: missing dependencies: " + ", ".join(missing))
        binary = Path(os.environ.get(
            "NNUE_EXPORT_INTEGRATION_TEST",
            Path(__file__).resolve().parents[2] / "build" / "nnue_export_integration_test",
        ))
        self.assertTrue(binary.is_file(), f"REAL NNUE WIDTH PARITY BLOCKED: required executable missing: {binary}")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cases = root / "cases.tsv"
            cases.write_text("".join(f"0.000000000\t{board.fen()}\n" for board in _positions()[:4]),
                             encoding="utf-8")
            for accumulator, hidden in ((64, 16), (256, 32)):
                feature_count = 40960
                zeros = [0.0] * (feature_count * accumulator)
                values = {
                    "white_bias": [0.0] * accumulator,
                    "black_bias": [0.0] * accumulator,
                    "white_transformer": zeros,
                    "black_transformer": zeros,
                    "linear1": [0.0] * (hidden * accumulator * 2),
                    "linear1_bias": [0.0] * hidden,
                    "linear2": [0.0] * (hidden * hidden),
                    "linear2_bias": [0.0] * hidden,
                    "output": [0.0] * hidden,
                    "output_bias": 0.0,
                }
                network = root / f"width-{accumulator}-{hidden}.nnue"
                write_weight_file(
                    network, values, feature_count=feature_count,
                    accumulator_size=accumulator, hidden_size=hidden,
                    transformer_scale=0.001, dense_scale=0.001, output_scale=100.0,
                )
                result = subprocess.run(
                    [str(binary), str(network), str(cases), "1.0", "2.0"],
                    text=True, capture_output=True, timeout=60, check=False,
                )
                self.assertEqual(result.returncode, 0, f"{accumulator}/{hidden}: {result.stderr}")


# --- Nonzero production-width coverage (S30-18) -----------------------------
# Correctness coverage only: it exercises the 64/16, 256/32, and 512/32 channel indexing
# and arithmetic with informative weights; it is not a strength result and does
# not favor either width.

WIDTH_SEED = 0x5EED3018
GRID = 0.001  # transformer, dense and bias values are snapped to this grid so
# checkpoint -> int16 export is exact up to float32 rounding.
UPPER_CHANNELS = 8
UPPER_HIDDEN = 4
CHECKPOINT_TOLERANCE = 0.05  # runtime units (float32 rounding only)

# (root FEN, UCI moves). Every move is validated by python-chess.
SPECIAL_SCENARIOS = (
    # castling, both colors, both wings, each side to move first
    ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "e1g1 e8c8 g1g2 c8b8"),
    ("r3k2r/8/8/8/8/8/8/R3K2R b KQkq - 0 1", "e8g8 e1c1 g8g7 c1b1"),
    # en passant, both colors
    ("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1", "e5d6 e8f8 d6d7"),
    ("4k3/8/8/8/3pP3/8/8/4K3 b - e3 0 1", "d4e3 e1d1 e3e2"),
    # promotions: every piece, both colors, quiet and capturing
    ("r3k3/1P6/8/8/8/8/8/4K3 w - - 0 1", "b7b8q e8d7"),
    ("r3k3/1P6/8/8/8/8/8/4K3 w - - 0 1", "b7b8r e8d7"),
    ("r3k3/1P6/8/8/8/8/8/4K3 w - - 0 1", "b7a8b e8d7"),
    ("r3k3/1P6/8/8/8/8/8/4K3 w - - 0 1", "b7a8n e8d7"),
    ("4k3/8/8/8/8/8/1p6/R3K3 b - - 0 1", "b2b1q e1d2"),
    ("4k3/8/8/8/8/8/1p6/R3K3 b - - 0 1", "b2b1r e1d2"),
    ("4k3/8/8/8/8/8/1p6/R3K3 b - - 0 1", "b2a1b e1d2"),
    ("4k3/8/8/8/8/8/1p6/R3K3 b - - 0 1", "b2a1n e1d2"),
    # king moves (refresh of the moving side's perspective), both colors
    ("r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
     "e1f1 e8e7 f1g1 e7e8"),
    ("r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 4 4",
     "e8e7 e1f1 e7e8 f1g1"),
)


def _random_scenarios():
    randomizer = random.Random(WIDTH_SEED)
    result = []
    roots = [chess.STARTING_FEN] * 3 + [
        "r1bqk2r/pppp1ppp/2n2n2/4p3/1b2P3/2N2N2/PPPP1PPP/R1BQKB1R b KQkq - 2 5",
        "r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 1",
        "3q3k/8/8/8/8/8/8/3RK3 w - - 0 1",
    ]
    for root in roots:
        board = chess.Board(root)
        moves = []
        for _ in range(14):
            legal = list(board.legal_moves)
            if not legal:
                break
            move = legal[randomizer.randrange(len(legal))]
            moves.append(move.uci())
            board.push(move)
        result.append((root, " ".join(moves)))
    return result


def _scenario_boards(root, moves):
    board = chess.Board(root)
    boards = [board.copy()]
    categories = set()
    for text in moves.split():
        move = chess.Move.from_uci(text)
        assert move in board.legal_moves, (root, text)
        mover = "white" if board.turn else "black"
        if board.is_castling(move):
            categories.add(f"castling-{mover}")
        if board.is_en_passant(move):
            categories.add(f"en-passant-{mover}")
        if move.promotion:
            categories.add(f"promotion-{mover}-{chess.piece_name(move.promotion)}")
        if board.piece_type_at(move.from_square) == chess.KING:
            categories.add(f"king-move-{mover}")
        board.push(move)
        boards.append(board.copy())
    return boards, categories


def _width_weights(accumulator, hidden):
    """Seeded informative weights; the last channels/units are strongly weighted."""
    generator = torch.Generator().manual_seed(WIDTH_SEED + accumulator)
    model = NnueModel(accumulator_size=accumulator, hidden_size=hidden)

    def snap(tensor):
        return torch.round(tensor / GRID) * GRID

    def uniform(shape, bound):
        return (torch.rand(shape, generator=generator) * 2 - 1) * bound

    with torch.no_grad():
        for transformer in (model.white_transformer, model.black_transformer):
            weights = uniform(tuple(transformer.weight.shape), 0.12)
            weights[:, -UPPER_CHANNELS:] *= 2.0
            transformer.weight.copy_(snap(weights))
        for bias in (model.white_bias, model.black_bias):
            bias.copy_(snap(0.5 + uniform((accumulator,), 0.2)))
        bound = (1.25 / accumulator) ** 0.5
        first = uniform((hidden, accumulator * 2), bound)
        first[-UPPER_HIDDEN:, :] *= 3.0
        first[:, accumulator - UPPER_CHANNELS:accumulator] *= 2.0  # upper white channels
        first[:, -UPPER_CHANNELS:] *= 2.0  # upper black channels
        model.linear1.weight.copy_(snap(first))
        model.linear1.bias.copy_(snap(0.4 + uniform((hidden,), 0.3)))
        model.linear2.weight.copy_(snap(uniform((hidden, hidden), 0.9 / hidden ** 0.5)))
        model.linear2.bias.copy_(snap(0.4 + uniform((hidden,), 0.3)))
        output = uniform((1, hidden), 1.0)
        output[:, -UPPER_HIDDEN:] *= 2.0
        model.output.weight.copy_(snap(output))
        model.output.bias.copy_(snap(torch.tensor([0.05])))
    model.eval()
    return model


def _binary(variable, name):
    path = Path(os.environ.get(variable, Path(__file__).resolve().parents[2] / "build" / name))
    return path


def _run_helper(command):
    return subprocess.run([str(item) for item in command], text=True, capture_output=True,
                          timeout=120, check=False)


def _write_mutated_network(source, destination, mutation, accumulator, hidden):
    """Write a deliberately wrong copy of a v1 payload (patched in the int16 domain)."""
    data = bytearray(source.read_bytes())
    header_size = 64  # fixed v1 header; the payload CRC32 sits at byte 48
    assert struct.unpack_from("<H", data, 10)[0] == header_size
    payload = numpy.frombuffer(memoryview(data)[header_size:], dtype="<i2")  # writable view
    features = 40960
    white_bias = payload[:accumulator]
    black_bias = payload[accumulator:2 * accumulator]
    white = payload[2 * accumulator:2 * accumulator + features * accumulator].reshape(features, accumulator)
    start = 2 * accumulator + features * accumulator
    black = payload[start:start + features * accumulator].reshape(features, accumulator)
    start += features * accumulator
    linear1 = payload[start:start + hidden * accumulator * 2].reshape(hidden, accumulator * 2)
    if mutation == "upper_channel_weight":
        # A wrong value in the highest white accumulator channel of every upper hidden unit.
        linear1[-UPPER_HIDDEN:, accumulator - 1] += int(1.5 / GRID)
    elif mutation == "upper_channel_index":
        # Off-by-one channel indexing in the upper half of the white transformer.
        half = accumulator // 2
        white[:, half:] = numpy.roll(white[:, half:], 1, axis=1)
    elif mutation == "dropped_perspective":
        black[:] = 0
        black_bias[:] = 0
    else:
        raise AssertionError(mutation)
    del white_bias, black_bias, white, black, linear1
    struct.pack_into("<I", data, 48, zlib.crc32(bytes(memoryview(data)[header_size:])) & 0xFFFFFFFF)
    destination.write_bytes(bytes(data))


class CppParityAssertions:
    """C++ helper assertions shared with other suites (not a TestCase itself)."""

    def _assert_export_matches_cpp(self, model, network, *, output_scale,
                                   checkpoint_tolerance):
        """Checkpoint model -> exported decode -> C++ float/integer and incremental paths.

        Every special and random scenario position is evaluated by the
        checkpoint model and by the decoded export (within
        ``checkpoint_tolerance`` runtime units); the decoded scores are then the
        expectations for the C++ integration and transition helpers at the
        standard parity tolerances. Returns the decoded header.
        """
        integration = _binary("NNUE_EXPORT_INTEGRATION_TEST", "nnue_export_integration_test")
        transition = _binary("NNUE_TRANSITION_TEST", "nnue_transition_test")
        for binary in (integration, transition):
            self.assertTrue(binary.is_file(), f"required C++ helper is missing: {binary}")
        scenarios = list(SPECIAL_SCENARIOS) + _random_scenarios()
        scenario_boards = [_scenario_boards(root, moves)[0] for root, moves in scenarios]
        all_boards = [board for boards in scenario_boards for board in boards]
        header, values = read_weight_file(network)
        scores = []
        with torch.no_grad():
            for board in all_boards:
                white, black = feature_indices(board)
                checkpoint_score = float(model([white], [black], board.turn).item()) * output_scale
                scores.append(evaluate_exported(header, values, board))
                self.assertAlmostEqual(scores[-1], checkpoint_score, delta=checkpoint_tolerance)
        root = Path(network).parent
        cases = root / f"{Path(network).stem}-cases.tsv"
        cases.write_text("".join(f"{score:.9f}\t{board.fen()}\n"
                                 for score, board in zip(scores, all_boards)), encoding="utf-8")
        self._assert_integration(integration, network, cases, scores, expect_pass=True)
        scenario_file = root / f"{Path(network).stem}-scenarios.tsv"
        offset = 0
        lines = []
        for (start, moves), boards in zip(scenarios, scenario_boards):
            expected = ",".join(f"{score:.9f}" for score in scores[offset:offset + len(boards)])
            lines.append(f"{start}\t{moves}\t{expected}\n")
            offset += len(boards)
        scenario_file.write_text("".join(lines), encoding="utf-8")
        self._assert_transition(transition, network, scenario_file, len(scenarios),
                                len(all_boards), expect_pass=True)
        return header

    def _assert_integration(self, binary, network, cases, scores, *, expect_pass):
        result = _run_helper([binary, network, cases, FLOAT_PARITY_TOLERANCE,
                              INTEGER_PARITY_TOLERANCE])
        records = parse_helper_tsv(result.stdout)
        _helper_build(records, INTEGRATION_HELPER, network)
        rows = [{"payload_score": score} for score in scores]
        measured = _integration_measurements(records, rows, FLOAT_PARITY_TOLERANCE,
                                             INTEGER_PARITY_TOLERANCE)
        if expect_pass:
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue(measured["passed"])
            self.assertEqual(measured["case_count"], len(scores))
        else:
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(measured["passed"])
            self.assertGreater(measured["float_failure_count"], 0)
            self.assertGreater(measured["integer_failure_count"], 0)

    def _assert_transition(self, binary, network, scenario_file, count, plies, *, expect_pass,
                           scenarios_only=False):
        result = _run_helper([binary, network, "--scenarios", scenario_file,
                              FLOAT_PARITY_TOLERANCE, INTEGER_PARITY_TOLERANCE,
                              *(["--scenarios-only"] if scenarios_only else [])])
        records = parse_helper_tsv(result.stdout)
        _helper_build(records, TRANSITION_HELPER, network)
        acceptance = records[("acceptance", "scenario_incremental_parity")]
        if expect_pass:
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(acceptance["status"], "pass")
            if not scenarios_only:
                self.assertEqual(
                    records[("acceptance", "candidate_search_rebuild_parity")]["status"], "pass")
            self.assertEqual(int(records[("measurement", "scenario_count")]["value"]), count)
            self.assertEqual(int(records[("measurement", "scenario_ply_count")]["value"]), plies)
            self.assertTrue(all(record["status"] == "pass" for (kind, key), record in records.items()
                                if kind == "case" and key.startswith("scenario-")))
        else:
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(acceptance["status"], "fail")
            self.assertTrue(any(record["status"] == "fail" for (kind, key), record in records.items()
                                if kind == "case" and key.startswith("scenario-")))


class NonzeroProductionWidthParityTest(CppParityAssertions, unittest.TestCase):
    def _check_width(self, accumulator, hidden):
        missing = _missing_dependencies()
        if missing:
            self.fail("NONZERO WIDTH PARITY BLOCKED: missing dependencies: " + ", ".join(missing))
        integration = _binary("NNUE_EXPORT_INTEGRATION_TEST", "nnue_export_integration_test")
        transition = _binary("NNUE_TRANSITION_TEST", "nnue_transition_test")
        for binary in (integration, transition):
            self.assertTrue(binary.is_file(), f"required C++ helper is missing: {binary}")

        scenarios = list(SPECIAL_SCENARIOS) + _random_scenarios()
        scenario_boards = []
        categories = set()
        for root, moves in scenarios:
            boards, found = _scenario_boards(root, moves)
            scenario_boards.append(boards)
            categories |= found
        expected_categories = {f"{kind}-{color}" for kind in ("castling", "en-passant", "king-move")
                               for color in ("white", "black")}
        expected_categories |= {f"promotion-{color}-{piece}" for color in ("white", "black")
                                for piece in ("queen", "rook", "bishop", "knight")}
        self.assertLessEqual(expected_categories - categories, set())
        all_boards = [board for boards in scenario_boards for board in boards]
        self.assertEqual({board.turn for board in all_boards}, {True, False})

        model = _width_weights(accumulator, hidden)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint, network, manifest = (root / name for name in
                                             ("model.pt", "model.nnue", "model.manifest.json"))
            dataset_manifest = root / "dataset.manifest.json"
            dataset_manifest.write_text(
                '{"fixture":"nonzero width parity","score_contract":{"target_scale":0.01}}\n',
                encoding="utf-8")
            dataset_hash = hashlib.sha256(dataset_manifest.read_bytes()).hexdigest()
            torch.save({
                "state_dict": model.state_dict(),
                "config": {"seed": WIDTH_SEED, "fixture": "parity", "feature_count": 40960,
                           "accumulator_size": accumulator, "hidden_size": hidden},
                "dataset_manifest_sha256": dataset_hash,
                "metadata": {"parity_seed": WIDTH_SEED, "model": "NnueModel",
                             "dataset_manifest": {"path": dataset_manifest.name,
                                                  "sha256": dataset_hash}},
            }, checkpoint)
            export_checkpoint(checkpoint, network, manifest, transformer_scale=GRID,
                              dense_scale=GRID, output_scale=OUTPUT_SCALE)
            header, values = read_weight_file(network)
            self.assertEqual((header.accumulator_size, header.hidden_size), (accumulator, hidden))

            # Checkpoint -> exported Python decode, and clipping statistics.
            scores = []
            with torch.no_grad():
                for board in all_boards:
                    white, black = feature_indices(board)
                    checkpoint_score = float(model([white], [black], board.turn).item()) * OUTPUT_SCALE
                    scores.append(evaluate_exported(header, values, board))
                    self.assertAlmostEqual(scores[-1], checkpoint_score, delta=CHECKPOINT_TOLERANCE)
            self.assertGreater(max(scores) - min(scores), 20.0)
            self.assertGreater(len({round(score, 3) for score in scores}), len(scores) // 2)
            self._assert_clipping(header, values, all_boards, accumulator, hidden)

            # C++ float/integer evaluation of every visited position.
            cases = root / "cases.tsv"
            cases.write_text("".join(f"{score:.9f}\t{board.fen()}\n"
                                     for score, board in zip(scores, all_boards)),
                             encoding="utf-8")
            self._assert_integration(integration, network, cases, scores, expect_pass=True)

            # Incremental update/restore through the production StateInfo path.
            scenario_file = root / "scenarios.tsv"
            offset = 0
            lines = []
            for (start, moves), boards in zip(scenarios, scenario_boards):
                expected = ",".join(f"{score:.9f}" for score in scores[offset:offset + len(boards)])
                lines.append(f"{start}\t{moves}\t{expected}\n")
                offset += len(boards)
            scenario_file.write_text("".join(lines), encoding="utf-8")
            plies = len(all_boards)
            self._assert_transition(transition, network, scenario_file, len(scenarios), plies,
                                    expect_pass=True)

            # Sensitivity: each deliberately wrong payload must be caught by
            # both the Python decode comparison and the C++ helpers.
            probe = list(zip(all_boards, scores))[:: max(1, len(all_boards) // 24)]
            for mutation in ("upper_channel_weight", "upper_channel_index", "dropped_perspective"):
                with self.subTest(mutation=mutation):
                    bad = root / f"bad-{mutation}.nnue"
                    _write_mutated_network(network, bad, mutation, accumulator, hidden)
                    bad_header, bad_decoded = read_weight_file(bad)
                    python_drift = max(abs(evaluate_exported(bad_header, bad_decoded, board) - score)
                                       for board, score in probe)
                    self.assertGreater(python_drift, 5 * INTEGER_PARITY_TOLERANCE)
                    self._assert_transition(transition, bad, scenario_file, len(scenarios),
                                            plies, expect_pass=False, scenarios_only=True)
            # The unmutated payload also passes through the cheap path, so the
            # failures above are attributable to the mutations alone.
            self._assert_transition(transition, network, scenario_file, len(scenarios), plies,
                                    expect_pass=True, scenarios_only=True)

    def _assert_clipping(self, header, values, boards, accumulator, hidden):
        weights = {side: numpy.asarray(values[f"{side}_transformer"], dtype=numpy.float64)
                   .reshape(-1, accumulator) for side in ("white", "black")}
        biases = {side: numpy.asarray(values[f"{side}_bias"], dtype=numpy.float64)
                  for side in ("white", "black")}
        linear1 = numpy.asarray(values["linear1"], dtype=numpy.float64).reshape(hidden, accumulator * 2)
        linear1_bias = numpy.asarray(values["linear1_bias"], dtype=numpy.float64)
        low = high = inside = hidden_low = hidden_high = hidden_inside = 0
        for board in boards:
            white_features, black_features = feature_indices(board)
            pre = {"white": biases["white"] + weights["white"][white_features].sum(axis=0),
                   "black": biases["black"] + weights["black"][black_features].sum(axis=0)}
            for side in ("white", "black"):
                upper = pre[side][-UPPER_CHANNELS:]
                low += int((upper < 0.0).sum())
                high += int((upper > 1.0).sum())
                inside += int(((upper >= 0.0) & (upper <= 1.0)).sum())
            clipped = [numpy.clip(pre[side], 0.0, 1.0) for side in ("white", "black")]
            ordered = clipped if board.turn else clipped[::-1]
            first = linear1_bias + linear1 @ numpy.concatenate(ordered)
            upper_hidden = first[-UPPER_HIDDEN:]
            hidden_low += int((upper_hidden < 0.0).sum())
            hidden_high += int((upper_hidden > 1.0).sum())
            hidden_inside += int(((upper_hidden >= 0.0) & (upper_hidden <= 1.0)).sum())
        for name, count in (("accumulator below 0", low), ("accumulator above 1", high),
                            ("accumulator unclipped", inside), ("hidden below 0", hidden_low),
                            ("hidden above 1", hidden_high), ("hidden unclipped", hidden_inside)):
            self.assertGreater(count, 0, f"upper {name} never occurred")

    def test_nonzero_64_16_checkpoint_export_and_cpp_paths(self):
        self._check_width(64, 16)

    def test_nonzero_256_32_checkpoint_export_and_cpp_paths(self):
        self._check_width(256, 32)

    def test_nonzero_512_32_checkpoint_export_and_cpp_paths(self):
        self._check_width(512, 32)


if __name__ == "__main__":
    unittest.main()
