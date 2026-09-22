import hashlib
import json
import struct
import tempfile
import unittest
from pathlib import Path

from training.nnue.export import export_checkpoint
from training.nnue.format import (
    FEATURE_LAYOUT_ID,
    HEADER_SIZE,
    MAGIC,
    quantize,
    read_header,
)


def tensor(shape, values):
    return {"shape": list(shape), "values": list(values)}


def fixture_state_dict():
    feature_count = 40960
    accumulator_size = 4
    hidden_size = 2
    transformer_size = feature_count * accumulator_size
    return {
        "white_bias": tensor((accumulator_size,), [0.0] * accumulator_size),
        "black_bias": tensor((accumulator_size,), [0.0] * accumulator_size),
        "white_transformer.weight": tensor(
            (feature_count, accumulator_size), [0.0] * transformer_size
        ),
        "black_transformer.weight": tensor(
            (feature_count, accumulator_size), [0.0] * transformer_size
        ),
        "linear1.weight": tensor(
            (hidden_size, accumulator_size * 2),
            [0.0] * (hidden_size * accumulator_size * 2),
        ),
        "linear1.bias": tensor((hidden_size,), [0.25, 0.5]),
        "linear2.weight": tensor((hidden_size, hidden_size), [1.0, 0.0, 0.0, 1.0]),
        "linear2.bias": tensor((hidden_size,), [0.0, 0.0]),
        "output.weight": tensor((1, hidden_size), [1.0, 2.0]),
        "output.bias": tensor((1,), [0.0]),
    }


class ExportTest(unittest.TestCase):
    def test_quantize_rounds_half_away_from_zero(self):
        self.assertEqual(quantize(0.5, 1.0), 1)
        self.assertEqual(quantize(-0.5, 1.0), -1)
        self.assertEqual(quantize(1.5, 1.0), 2)
        self.assertEqual(quantize(-1.5, 1.0), -2)
        with self.assertRaises(ValueError):
            quantize(32767.5, 1.0)

    def test_export_writes_v1_file_and_score_contract_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "checkpoint.json"
            output = root / "candidate.nnue"
            manifest = root / "candidate.json"
            dataset = root / "dataset.json"
            config = root / "config.json"
            dataset.write_text('{"records": 4}\n', encoding="utf-8")
            config.write_text('{"seed": 7}\n', encoding="utf-8")
            checkpoint.write_text(
                json.dumps(
                    {
                        "state_dict": fixture_state_dict(),
                        "metadata": {
                            "dataset_manifest": dataset.name,
                            "config_manifest": config.name,
                        },
                    }
                ),
                encoding="utf-8",
            )

            export_checkpoint(
                checkpoint,
                output,
                manifest,
                transformer_scale=0.25,
                dense_scale=0.25,
                output_scale=100.0,
            )

            header = read_header(output)
            self.assertEqual(header.magic, MAGIC)
            self.assertEqual(header.header_size, HEADER_SIZE)
            self.assertEqual(header.feature_layout_id, FEATURE_LAYOUT_ID)
            self.assertEqual(header.accumulator_size, 4)
            self.assertEqual(header.hidden_size, 2)
            self.assertEqual(header.output_scale, 100.0)

            saved = json.loads(manifest.read_text(encoding="utf-8"))
            self.assertEqual(saved["feature_layout_id"], FEATURE_LAYOUT_ID)
            self.assertEqual(
                saved["output_units"], "normalized_evaluator_units"
            )
            self.assertEqual(saved["score_contract"]["perspective"], "side_to_move")
            self.assertEqual(saved["score_contract"]["teacher_target_scale"], 0.01)
            self.assertEqual(saved["score_contract"]["uci_cp_conversion"], "none")
            self.assertEqual(saved["architecture"]["feature_count"], 40960)
            self.assertEqual(saved["output_scale"], 100.0)
            self.assertEqual(
                saved["dataset_manifest"]["sha256"],
                hashlib.sha256(dataset.read_bytes()).hexdigest(),
            )
            self.assertEqual(
                saved["config_manifest"]["sha256"],
                hashlib.sha256(config.read_bytes()).hexdigest(),
            )
            self.assertEqual(
                saved["network"]["sha256"],
                hashlib.sha256(output.read_bytes()).hexdigest(),
            )

            malformed = bytearray(output.read_bytes())
            malformed[12:16] = struct.pack("<I", FEATURE_LAYOUT_ID + 1)
            bad_output = root / "bad.nnue"
            bad_output.write_bytes(malformed)
            with self.assertRaisesRegex(ValueError, "feature layout"):
                read_header(bad_output)

    def test_export_rejects_missing_state_dict_key(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "checkpoint.json"
            checkpoint.write_text(json.dumps({"state_dict": {}}), encoding="utf-8")
            with self.assertRaises(ValueError):
                export_checkpoint(
                    checkpoint,
                    root / "candidate.nnue",
                    root / "candidate.json",
                    transformer_scale=1.0,
                    dense_scale=1.0,
                    output_scale=1.0,
                )


if __name__ == "__main__":
    unittest.main()
