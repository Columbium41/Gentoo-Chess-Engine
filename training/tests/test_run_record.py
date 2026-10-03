import tempfile
import unittest
from pathlib import Path

from training.run_record import build_run_record, continuation_differences


class RunRecordTest(unittest.TestCase):
    def test_records_hashes_config_seed_and_invocation_origin(self):
        with tempfile.TemporaryDirectory() as directory:
            code = Path(directory) / "tool.py"
            data = Path(directory) / "data.json"
            code.write_text("pass\n")
            data.write_text("{}\n")
            record = build_run_record(
                tool="training", config={"epochs": 2}, seed=5,
                invocation=["python", "tool.py", "--epochs", "2"],
                invocation_source="reconstructed", input_paths={"data": data},
                code_paths=[code],
            )
        self.assertEqual(record["seed"], 5)
        self.assertEqual(record["config"], {"epochs": 2})
        self.assertEqual(record["invocation"]["source"], "reconstructed")
        self.assertEqual(record["inputs"]["data"]["verification"], "verified_local")
        self.assertEqual(len(record["code"][str(code.resolve())]), 64)
        self.assertIn("python", record["dependencies"])
        self.assertIn("deterministic", record)
        self.assertIn("threads", record)

    def test_continuation_differences_detect_code_threads_and_missing_parent(self):
        with tempfile.TemporaryDirectory() as directory:
            code = Path(directory) / "loss.py"
            code.write_text("a\n")
            parent = build_run_record(tool="t", config={}, code_paths=[code])
            self.assertEqual(continuation_differences(parent, parent), [])
            code.write_text("b\n")
            child = build_run_record(tool="t", config={}, code_paths=[code],
                                     resume={"start_epoch": 1})
        self.assertEqual(child["resume"], {"start_epoch": 1})
        child["threads"] = {**child["threads"], "torch_intraop": 99}
        child["deterministic"] = not parent["deterministic"]
        self.assertEqual(continuation_differences(parent, child), [
            "code changed: loss.py", "threads changed: torch_intraop",
            "deterministic setting changed"])
        self.assertEqual(continuation_differences(None, child),
                         ["parent run record is missing or unsupported"])


if __name__ == "__main__":
    unittest.main()
