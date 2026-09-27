import hashlib
import json
import os
import random
import subprocess
import tempfile
import unittest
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
from training.nnue.format import read_weight_file
from training.nnue.features import feature_indices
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


def _clip(value):
    return max(0.0, min(1.0, value))


def _evaluate_exported(header, values, board):
    white_features, black_features = feature_indices(board)
    size = header.accumulator_size

    def accumulate(bias, weights, features):
        return [
            _clip(
                bias[index]
                + sum(weights[feature * size + index] for feature in features)
            )
            for index in range(size)
        ]

    white = accumulate(values["white_bias"], values["white_transformer"], white_features)
    black = accumulate(values["black_bias"], values["black_transformer"], black_features)
    inputs = (white + black) if board.turn else (black + white)

    def dense(weights, bias, inputs, rows, columns):
        return [
            _clip(
                bias[row]
                + sum(
                    weights[row * columns + column] * inputs[column]
                    for column in range(columns)
                )
            )
            for row in range(rows)
        ]

    hidden = dense(
        values["linear1"],
        values["linear1_bias"],
        inputs,
        header.hidden_size,
        size * 2,
    )
    second_hidden = dense(
        values["linear2"],
        values["linear2_bias"],
        hidden,
        header.hidden_size,
        header.hidden_size,
    )
    return (
        values["output_bias"]
        + sum(weight * value for weight, value in zip(values["output"], second_hidden))
    ) * header.output_scale


def _write_cases(path, network):
    header, values = read_weight_file(network)
    with path.open("w", encoding="utf-8") as output:
        for board in _positions():
            score = _evaluate_exported(header, values, board)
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
                '{"fixture":"deterministic real-model parity"}\n',
                encoding="utf-8",
            )
            dataset_hash = hashlib.sha256(dataset_manifest.read_bytes()).hexdigest()
            torch.save(
                {
                    "state_dict": model.state_dict(),
                    "config": {"seed": 0x5EED5EED, "fixture": "parity"},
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


if __name__ == "__main__":
    unittest.main()
