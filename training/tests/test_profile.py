import tempfile
import unittest
from pathlib import Path

import torch

from training.tests.test_train import fixture
if torch is not None:
    from training.nnue.profile import profile_dataset


@unittest.skipUnless(torch is not None, "PyTorch is not installed")
class ProfileTest(unittest.TestCase):
    def test_separate_workers_compare_outputs_gradients_and_update(self):
        with tempfile.TemporaryDirectory() as directory:
            train, _, _ = fixture(Path(directory))
            result = profile_dataset(train, sample_count=4, batch_size=2, seed=13,
                                     threads=1)
            self.assertEqual(result["legacy"]["sample_count"], 4)
            self.assertEqual(result["embedding_bag"]["sample_count"], 4)
            self.assertEqual(result["legacy"]["run_record"]["config_sha256"],
                             result["embedding_bag"]["run_record"]["config_sha256"])
            self.assertTrue(all(item["within_tolerance"]
                                for item in result["comparison"].values()))
            self.assertEqual(result["legacy"]["batch_count"], 2)
            self.assertGreater(result["legacy"]["evaluation"]["legacy_accumulate_calls"], 0)
            self.assertEqual(result["embedding_bag"]["evaluation"]["legacy_accumulate_calls"], 0)
            for worker in ("legacy", "embedding_bag"):
                evaluation = result[worker]["evaluation"]
                self.assertGreater(evaluation["evaluation_seconds"], 0.0)
                self.assertGreater(evaluation["evaluation_samples_per_second"], 0.0)
                self.assertGreater(evaluation["evaluation_peak_rss_bytes"], 0)
                self.assertEqual(evaluation["evaluation_sample_count"], 4)
            for name in ("final_parameters", "evaluation_predictions",
                         "exported_parameters"):
                self.assertTrue(result["comparison"][name]["within_tolerance"], name)
            exported = result["comparison"]["exported_parameters"]
            self.assertGreater(exported["parameter_count"], 16_384)
            self.assertLessEqual(exported["quantize_primitive_sample_count"], 16_384)
            self.assertTrue(exported["roundtrip_within_tolerance"])
            self.assertEqual(result["configuration"]["evaluation_sample_count"], 4)
            self.assertEqual(result["configuration"]["quantization_scales"], {
                "transformer": 0.001, "dense": 0.001, "output": 100.0,
            })
            self.assertIn("evaluation_predictions", result["numeric_limits"])
            for worker in ("legacy", "embedding_bag"):
                for run_name in ("run_record",):
                    code = result[worker][run_name]["code"]
                    for name in ("features.py", "sample_positions.py", "teacher.py",
                                 "spec.py", "run_record.py", "artifacts.py", "format.py"):
                        self.assertTrue(any(path.endswith(name) for path in code), name)
                    self.assertTrue(any(path.endswith("export.py") for path in code))
                evaluation_code = result[worker]["evaluation"]["run_record"]["code"]
                self.assertTrue(any(path.endswith("features.py") for path in evaluation_code))


if __name__ == "__main__":
    unittest.main()
