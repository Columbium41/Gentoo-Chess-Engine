import hashlib
import json
import os
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

from training.nnue.export import export_checkpoint
from training.nnue.format import PAYLOAD_ORDER, read_weight_file
from training.nnue.parity import parse_helper_tsv


FEATURE_COUNT = 40960
ACCUMULATOR_SIZE = 2
HIDDEN_SIZE = 2
TRANSFORMER_SCALE = 0.05
DENSE_SCALE = 0.05
OUTPUT_SCALE = 100.0
WHITE_PAWN_FROM_A1_KING = 329
BLACK_PAWN_FROM_C1_KING = 37169


def tensor(shape, values):
    return {"shape": list(shape), "values": list(values)}


def parity_state_dict():
    transformer_size = FEATURE_COUNT * ACCUMULATOR_SIZE
    white_transformer = [0.0] * transformer_size
    black_transformer = [0.0] * transformer_size
    white_transformer[WHITE_PAWN_FROM_A1_KING * ACCUMULATOR_SIZE] = 0.5
    black_transformer[BLACK_PAWN_FROM_C1_KING * ACCUMULATOR_SIZE + 1] = 0.25
    return {
        "white_bias": tensor((2,), [0.1, 0.2]),
        "black_bias": tensor((2,), [0.3, 0.4]),
        "white_transformer.weight": tensor(
            (FEATURE_COUNT, ACCUMULATOR_SIZE), white_transformer
        ),
        "black_transformer.weight": tensor(
            (FEATURE_COUNT, ACCUMULATOR_SIZE), black_transformer
        ),
        "linear1.weight": tensor((2, 4), [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]),
        "linear1.bias": tensor((2,), [0.0, 0.0]),
        "linear2.weight": tensor((2, 2), [1.0, 0.0, 0.0, 1.0]),
        "linear2.bias": tensor((2,), [0.0, 0.0]),
        "output.weight": tensor((1, 2), [1.0, 2.0]),
        "output.bias": tensor((1,), [0.0]),
    }


def reference_score(values, output_scale, side_to_move):
    white = [
        values["white_bias"][0]
        + values["white_transformer"][WHITE_PAWN_FROM_A1_KING * 2],
        values["white_bias"][1],
    ]
    black = [
        values["black_bias"][0],
        values["black_bias"][1]
        + values["black_transformer"][BLACK_PAWN_FROM_C1_KING * 2 + 1],
    ]
    inputs = white + black if side_to_move == "white" else black + white
    def layer(weights, bias, inputs, rows, columns):
        return [
            max(
                0.0,
                min(
                    1.0,
                    bias[row]
                    + sum(
                        weights[row * columns + column] * inputs[column]
                        for column in range(columns)
                    ),
                ),
            )
            for row in range(rows)
        ]

    hidden = layer(
        values["linear1"], values["linear1_bias"], inputs, HIDDEN_SIZE, 4
    )
    second_hidden = layer(
        values["linear2"], values["linear2_bias"], hidden, HIDDEN_SIZE, 2
    )
    return (
        values["output_bias"]
        + sum(values["output"][index] * second_hidden[index] for index in range(2))
    ) * output_scale


def write_exported_cases(path, values, output_scale):
    fen = "8/8/8/8/8/8/1p6/K1k5"
    with path.open("w", encoding="utf-8") as output:
        for side in ("white", "black"):
            output.write(
                f"{reference_score(values, output_scale, side):.9f}\t"
                f"{fen} {'w' if side == 'white' else 'b'} - - 0 1\n"
            )


class ExportParityTest(unittest.TestCase):
    def test_json_export_has_exact_v1_payload_and_side_to_move_reference_scores(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "checkpoint.json"
            network = root / "candidate.nnue"
            manifest = root / "candidate.manifest.json"
            dataset = root / "dataset.manifest.json"
            dataset.write_text('{"fixture":"parity","score_contract":{"target_scale":0.01}}\n', encoding="utf-8")
            dataset_hash = hashlib.sha256(dataset.read_bytes()).hexdigest()
            checkpoint.write_text(
                json.dumps({
                    "state_dict": parity_state_dict(),
                    "config": {"seed": 1, "fixture": "parity", "feature_count": FEATURE_COUNT,
                               "accumulator_size": ACCUMULATOR_SIZE, "hidden_size": HIDDEN_SIZE},
                    "dataset_manifest_sha256": dataset_hash,
                    "metadata": {
                        "dataset_manifest": {
                            "path": dataset.name,
                            "sha256": dataset_hash,
                        }
                    },
                }),
                encoding="utf-8",
            )
            export_checkpoint(
                checkpoint,
                network,
                manifest,
                transformer_scale=TRANSFORMER_SCALE,
                dense_scale=DENSE_SCALE,
                output_scale=OUTPUT_SCALE,
            )

            header, values = read_weight_file(network)
            saved_manifest = json.loads(manifest.read_text(encoding="utf-8"))
            self.assertEqual(saved_manifest["format"]["payload_order"], list(PAYLOAD_ORDER))
            self.assertEqual(saved_manifest["output_units"], "normalized_evaluator_units")
            self.assertEqual(saved_manifest["score_contract"], {
                "model_output_units": "normalized_evaluator_units",
                "runtime_score_units": "integer_runtime_score",
                "output_scale": OUTPUT_SCALE,
                "perspective": "side_to_move",
                "teacher_target_scale": 0.01,
                "teacher_target_units": "normalized_evaluator_units",
                "runtime_rounding": "half_away_from_zero",
                "uci_cp_conversion": "none",
                "dataset_target_scale": 0.01,
            })
            self.assertEqual(header.payload_size, network.stat().st_size - 64)
            self.assertEqual(
                saved_manifest["network"]["sha256"],
                hashlib.sha256(network.read_bytes()).hexdigest(),
            )
            self.assertEqual(
                saved_manifest["network"]["payload_crc32"], header.payload_crc32
            )
            payload = network.read_bytes()[64:]
            white_offset = (2 + 2 + WHITE_PAWN_FROM_A1_KING * 2) * 2
            black_offset = (
                2 + 2 + FEATURE_COUNT * 2 + BLACK_PAWN_FROM_C1_KING * 2
            ) * 2
            self.assertEqual(struct.unpack_from("<hh", payload, white_offset), (10, 0))
            self.assertEqual(struct.unpack_from("<hh", payload, black_offset), (0, 5))
            self.assertAlmostEqual(
                values["white_transformer"][WHITE_PAWN_FROM_A1_KING * 2],
                0.5,
                delta=1.0e-6,
            )
            self.assertAlmostEqual(
                values["white_transformer"][WHITE_PAWN_FROM_A1_KING * 2 + 1],
                0.0,
                delta=1.0e-6,
            )
            self.assertAlmostEqual(
                values["black_transformer"][BLACK_PAWN_FROM_C1_KING * 2],
                0.0,
                delta=1.0e-6,
            )
            self.assertAlmostEqual(
                values["black_transformer"][BLACK_PAWN_FROM_C1_KING * 2 + 1],
                0.25,
                delta=1.0e-6,
            )
            self.assertAlmostEqual(
                reference_score(values, header.output_scale, "white"),
                190.0,
                delta=2.0e-5,
            )
            self.assertAlmostEqual(
                reference_score(values, header.output_scale, "black"),
                70.0,
                delta=2.0e-5,
            )

    @staticmethod
    def integration_binary():
        return Path(
            os.environ.get(
                "NNUE_EXPORT_INTEGRATION_TEST",
                Path(__file__).resolve().parents[2] / "build" / "nnue_export_integration_test",
            )
        )

    def test_cpp_integration_scores_the_python_exported_fixture(self):
        binary = self.integration_binary()
        self.assertTrue(
            binary.is_file(),
            f"required nnue_export_integration_test is missing: {binary}; "
            "build the target or set NNUE_EXPORT_INTEGRATION_TEST",
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "checkpoint.json"
            network = root / "candidate.nnue"
            dataset = root / "dataset.manifest.json"
            dataset.write_text('{"fixture":"parity","score_contract":{"target_scale":0.01}}\n', encoding="utf-8")
            dataset_hash = hashlib.sha256(dataset.read_bytes()).hexdigest()
            checkpoint.write_text(
                json.dumps({
                    "state_dict": parity_state_dict(),
                    "config": {"seed": 1, "fixture": "parity", "feature_count": FEATURE_COUNT,
                               "accumulator_size": ACCUMULATOR_SIZE, "hidden_size": HIDDEN_SIZE},
                    "dataset_manifest_sha256": dataset_hash,
                    "metadata": {
                        "dataset_manifest": {
                            "path": dataset.name,
                            "sha256": dataset_hash,
                        }
                    },
                }),
                encoding="utf-8",
            )
            export_checkpoint(
                checkpoint,
                network,
                root / "candidate.manifest.json",
                transformer_scale=TRANSFORMER_SCALE,
                dense_scale=DENSE_SCALE,
                output_scale=OUTPUT_SCALE,
            )
            header, values = read_weight_file(network)
            cases = root / "candidate-cases.tsv"
            write_exported_cases(cases, values, header.output_scale)
            result = subprocess.run(
                [
                    str(binary),
                    str(network),
                    str(cases),
                    "1.0",
                    "1.0",
                ],
                text=True,
                capture_output=True,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            records = parse_helper_tsv(result.stdout)
            self.assertEqual(records[("metadata", "helper")]["value"],
                             "nnue_export_integration_test")
            self.assertEqual(len(records[("metadata", "build_identity")]["value"]), 64)
            self.assertEqual(records[("measurement", "case_count")]["value"], "2")
            self.assertLessEqual(float(records[("measurement", "max_float_drift")]["value"]), 1.0)
            self.assertLessEqual(float(records[("measurement", "max_integer_drift")]["value"]), 1.0)
            for key in ("corrupt_payload_rejected", "candidate_float_parity",
                        "candidate_integer_parity"):
                self.assertEqual(records[("acceptance", key)]["status"], "pass")
            self.assertEqual({key for kind, key in records if kind == "case"}, {"1", "2"})

            # A mismatching case is reported with its measured drift, not just an exit code.
            mismatch = root / "mismatch-cases.tsv"
            mismatch.write_text(cases.read_text().replace("190.", "193.", 1), encoding="utf-8")
            result = subprocess.run(
                [str(binary), str(network), str(mismatch), "1.0", "1.0"],
                text=True, capture_output=True, check=False,
            )
            self.assertEqual(result.returncode, 1)
            records = parse_helper_tsv(result.stdout)
            self.assertEqual(records[("acceptance", "candidate_float_parity")]["status"], "fail")
            self.assertEqual(records[("measurement", "float_failure_count")]["value"], "1")
            self.assertAlmostEqual(float(records[("measurement", "max_float_drift")]["value"]), 3.0,
                                   delta=1.0e-3)

    def test_cpp_corruption_fixture_leaves_read_only_candidate_directory_untouched(self):
        binary = self.integration_binary()
        self.assertTrue(binary.is_file(), f"required nnue_export_integration_test is missing: {binary}")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            candidate_dir = root / "candidate"
            candidate_dir.mkdir()
            checkpoint = root / "checkpoint.json"
            network = candidate_dir / "candidate.nnue"
            dataset = root / "dataset.manifest.json"
            dataset.write_text('{"fixture":"parity","score_contract":{"target_scale":0.01}}\n', encoding="utf-8")
            dataset_hash = hashlib.sha256(dataset.read_bytes()).hexdigest()
            checkpoint.write_text(json.dumps({
                "state_dict": parity_state_dict(),
                "config": {"seed": 1, "fixture": "parity", "feature_count": FEATURE_COUNT,
                           "accumulator_size": ACCUMULATOR_SIZE, "hidden_size": HIDDEN_SIZE},
                "dataset_manifest_sha256": dataset_hash,
                "metadata": {"dataset_manifest": {"path": dataset.name, "sha256": dataset_hash}},
            }), encoding="utf-8")
            export_checkpoint(checkpoint, network, root / "candidate.manifest.json",
                              transformer_scale=TRANSFORMER_SCALE, dense_scale=DENSE_SCALE,
                              output_scale=OUTPUT_SCALE)
            header, values = read_weight_file(network)
            cases = root / "cases.tsv"
            write_exported_cases(cases, values, header.output_scale)
            sentinel = candidate_dir / "candidate.nnue.corrupt"
            sentinel.write_bytes(b"pre-existing sentinel\n")
            before = {path.name: path.read_bytes() for path in candidate_dir.iterdir()}
            try:
                for mode in (0o755, 0o555):
                    os.chmod(candidate_dir, mode)
                    for arguments in ((str(network), str(cases), "1.0", "1.0"), (str(network),)):
                        with self.subTest(mode=oct(mode), arguments=len(arguments)):
                            result = subprocess.run([str(binary), *arguments], text=True,
                                                    capture_output=True, check=False)
                            self.assertEqual(result.returncode, 0, result.stderr)
                            self.assertEqual(
                                {path.name: path.read_bytes() for path in candidate_dir.iterdir()},
                                before)
            finally:
                os.chmod(candidate_dir, 0o755)


if __name__ == "__main__":
    unittest.main()
