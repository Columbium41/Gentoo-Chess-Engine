import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import torch

from training.nnue.export import export_checkpoint
from training.nnue.model import NnueModel
from training.nnue.parity import (
    FLOAT_TOLERANCE,
    INTEGER_TOLERANCE,
    QUANTIZATION_TOLERANCE,
    REQUIRED_COVERAGE,
    run_parity,
    verify_parity_report,
    _sha256,
    _canonical_hash,
    POSITION_SET,
    _source_closure,
    _parity_code_paths,
)
from training.run_record import build_run_record


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class CandidateParityTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        for name in ("integration", "transition"):
            (self.root / name).write_bytes(name.encode())
        self.manifest = self.root / "manifest.json"
        self.checkpoint = self.root / "checkpoint.pt"
        self.network = self.root / "network.nnue"
        self.integration = self.root / "integration"
        self.transition = self.root / "transition"
        self.report = self.root / "report.json"
        self.heldout_inputs = {}
        torch.manual_seed(2)
        model = NnueModel(accumulator_size=64, hidden_size=16)
        dataset = self.root / "dataset.json"
        dataset.write_text('{"score_contract":{"target_scale":0.01}}\n')
        dataset_hash = sha(dataset)
        config = {"feature_count": 40960, "accumulator_size": 64,
                  "hidden_size": 16, "seed": 2}
        torch.save({"state_dict": model.state_dict(), "config": config,
                    "dataset_manifest_sha256": dataset_hash,
                    "metadata": {"dataset_manifest": {
                        "path": dataset.name, "sha256": dataset_hash}}}, self.checkpoint)
        export_checkpoint(self.checkpoint, self.network, self.manifest,
                          transformer_scale=0.001, dense_scale=0.001,
                          output_scale=100.0)
        for name in ("labels.jsonl", "challenge.json", "label-manifest.json",
                     "split-source.jsonl", "train.nnd", "validation.nnd"):
            path = self.root / name
            path.write_text(name, encoding="utf-8")
            self.heldout_inputs[name] = {"path": str(path.resolve()), "sha256": sha(path)}
        self.value = {
            "parity_report_version": 1,
            "kind": "nnue-candidate-parity",
            "status": "passed",
            "required_coverage_satisfied": True,
            "candidate": {
                "checkpoint": {"path": str(self.checkpoint.resolve()), "sha256": sha(self.checkpoint)},
                "network": {"path": str(self.network.resolve()), "sha256": sha(self.network)},
                "manifest": {"path": str(self.manifest.resolve()), "sha256": sha(self.manifest)},
                "architecture": {"accumulator_size": 64, "hidden_size": 16},
                "fixture": False,
            },
            "binaries": {
                "integration": {"path": str(self.integration.resolve()), "sha256": sha(self.integration)},
                "transition": {"path": str(self.transition.resolve()), "sha256": sha(self.transition)},
            },
            "tolerances": {
                "quantization_runtime_units": QUANTIZATION_TOLERANCE,
                "float_runtime_units": FLOAT_TOLERANCE,
                "integer_runtime_units": INTEGER_TOLERANCE,
            },
            "position_set": {"path": "positions.json", "sha256": "a" * 64},
            "coverage": {name: True for name in REQUIRED_COVERAGE},
            "heldout": {
                "proof_status": "verified", "selected": [{}] * 16,
                "labels": self.heldout_inputs["labels.jsonl"],
                "challenge_manifest": self.heldout_inputs["challenge.json"],
                "label_manifest": self.heldout_inputs["label-manifest.json"],
                "candidate_dataset_manifest": {"path": str((self.root / "dataset.json").resolve()),
                                                "sha256": sha(self.root / "dataset.json")},
                "candidate_split_source": self.heldout_inputs["split-source.jsonl"],
                "candidate_train_nnd": self.heldout_inputs["train.nnd"],
                "candidate_validation_nnd": self.heldout_inputs["validation.nnd"],
            },
            "quantization": {"status": "passed", "max_absolute_delta_runtime_units": 0.0,
                            "tolerance_runtime_units": QUANTIZATION_TOLERANCE},
            "integration": {"returncode": 0, "status": "passed"},
            "transition": {"returncode": 0, "status": "passed",
                           "candidate_search_rebuild_parity": True},
            "tool": {"path": str(Path(__file__).resolve().parents[1] / "nnue" / "parity.py"),
                     "sha256": _sha256(Path(__file__).resolve().parents[1] / "nnue" / "parity.py")},
            "position_set": {"path": str(POSITION_SET.resolve()), "sha256": _sha256(POSITION_SET)},
            "source_closure": _source_closure(),
            "run_record": build_run_record(
                tool="nnue-candidate-parity-v1", config={"fixture_test": True},
                invocation=("run_parity",), invocation_source="reconstructed",
                input_paths={"checkpoint": self.checkpoint, "network": self.network,
                             "manifest": self.manifest, "integration_binary": self.integration,
                             "transition_binary": self.transition, "position_set": POSITION_SET},
                code_paths=_parity_code_paths(),
            ),
        }

    def tearDown(self):
        self.temp.cleanup()

    def save_report(self):
        self.value.pop("report_sha256", None)
        self.value["report_sha256"] = _canonical_hash(self.value)
        self.report.write_text(json.dumps(self.value))

    def test_accepts_current_complete_candidate_evidence(self):
        self.save_report()
        result = verify_parity_report(
            self.report, self.manifest,
            integration_binary=self.integration,
            transition_binary=self.transition,
        )
        self.assertEqual(result["status"], "passed")

    def test_rejects_stale_behavior_dependency_even_when_report_digest_is_recomputed(self):
        self.value["source_closure"]["code"]["training/nnue/features.py"] = "0" * 64
        self.save_report()
        with self.assertRaisesRegex(ValueError, "source closure is stale"):
            verify_parity_report(self.report, self.manifest)

    def test_rejects_checkpoint_hash_mismatch_in_network_manifest(self):
        value = json.loads(self.manifest.read_text())
        value["checkpoint"]["sha256"] = "0" * 64
        self.manifest.write_text(json.dumps(value))
        self.save_report()
        with self.assertRaisesRegex(ValueError, "checkpoint checksum"):
            verify_parity_report(self.report, self.manifest)

    def test_rejects_wrong_candidate_network_and_stale_binary(self):
        self.value["candidate"]["network"]["sha256"] = "0" * 64
        self.save_report()
        with self.assertRaisesRegex(ValueError, "candidate network"):
            verify_parity_report(self.report, self.manifest)

        self.value["candidate"]["network"]["sha256"] = sha(self.network)
        self.save_report()
        self.integration.write_bytes(b"rebuilt")
        with self.assertRaisesRegex(ValueError, "integration binary"):
            verify_parity_report(
                self.report, self.manifest, integration_binary=self.integration
            )

    def test_rejects_missing_required_coverage_and_invalid_tolerance(self):
        self.value["coverage"][REQUIRED_COVERAGE[0]] = False
        self.save_report()
        with self.assertRaisesRegex(ValueError, "coverage"):
            verify_parity_report(self.report, self.manifest)

        self.value["coverage"][REQUIRED_COVERAGE[0]] = True
        self.value["tolerances"]["integer_runtime_units"] = 2.1
        self.save_report()
        with self.assertRaisesRegex(ValueError, "tolerance"):
            verify_parity_report(self.report, self.manifest)

    def test_rejects_failure_and_fixture_evidence(self):
        self.value["status"] = "failed"
        self.save_report()
        with self.assertRaisesRegex(ValueError, "failed"):
            verify_parity_report(self.report, self.manifest)

        self.value["status"] = "passed"
        self.value["candidate"]["fixture"] = True
        self.save_report()
        with self.assertRaisesRegex(ValueError, "fixture"):
            verify_parity_report(self.report, self.manifest)

    def test_rejects_stale_report_candidate_identity(self):
        self.save_report()
        self.checkpoint.write_bytes(b"new checkpoint")
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            verify_parity_report(self.report, self.manifest)

    def test_invalid_tolerance_writes_failure_evidence(self):
        result = run_parity(
            self.checkpoint, self.network, self.manifest, self.integration,
            self.transition, self.report, integer_tolerance=float("nan"),
        )
        self.assertEqual(result["status"], "failed")
        self.assertIn("integer tolerance", result["failures"][0])
        self.assertEqual(json.loads(self.report.read_text())["status"], "failed")

    def test_report_destination_cannot_alias_checkpoint(self):
        before = self.checkpoint.read_bytes()
        with self.assertRaisesRegex(ValueError, "aliases an input|collid"):
            run_parity(
                self.checkpoint, self.network, self.manifest, self.integration,
                self.transition, self.checkpoint,
            )
        self.assertEqual(self.checkpoint.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
