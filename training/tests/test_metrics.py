import tempfile
import unittest
from pathlib import Path

try:
    import torch
except ModuleNotFoundError:
    torch = None

from training.tests.test_train import fixture
from training.nnue.dataset import read_dataset

if torch is not None:
    from training.nnue.model import NnueModel
    from training.nnue.validate import METRIC_VERSION, validate_model


@unittest.skipUnless(torch is not None, "PyTorch is not installed")
class MetricTest(unittest.TestCase):
    def test_validation_exposes_sign_material_magnitude_and_baselines(self):
        with tempfile.TemporaryDirectory() as directory:
            train, _, _ = fixture(Path(directory))
            model = NnueModel(accumulator_size=4, hidden_size=8)
            with torch.no_grad():
                for parameter in model.parameters():
                    parameter.zero_()

            result = validate_model(train, model, {"batch_size": 3})
            self.assertEqual(METRIC_VERSION, 2)
            self.assertEqual(result["metric_version"], METRIC_VERSION)
            for key in ("mae", "bias", "mean_abs_prediction", "mean_abs_target",
                        "sign_classes", "zero_baseline", "constant_baseline",
                        "by_material", "by_target_magnitude", "by_color", "by_joint"):
                self.assertIn(key, result)
            self.assertEqual(result["sign_classes"]["positive"]["recall"], 0.0)
            self.assertEqual(result["sign_classes"]["negative"]["recall"], 0.0)
            self.assertEqual(result["zero_baseline"]["mae"], result["mae"])
            self.assertTrue(result["by_material"])
            self.assertTrue(result["by_joint"])
            self.assertEqual(sum(row["count"] for row in result["by_color"].values()),
                             result["count"])
            records = list(read_dataset(train))
            self.assertEqual(result["by_color"]["white"]["count"],
                             sum(bool(record.side_to_move) for record in records))
            self.assertEqual(result["by_color"]["black"]["count"],
                             sum(not record.side_to_move for record in records))

    def test_non_finite_predictions_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            train, _, _ = fixture(Path(directory))
            model = NnueModel(accumulator_size=4, hidden_size=8)

            def non_finite(*_args):
                return torch.tensor([float("nan")] * 3)

            from unittest.mock import patch
            with patch("training.nnue.validate._predictions", non_finite):
                with self.assertRaisesRegex(ValueError, "finite"):
                    validate_model(train, model, {"batch_size": 3})


if __name__ == "__main__":
    unittest.main()
