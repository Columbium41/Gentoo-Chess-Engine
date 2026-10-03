import hashlib
import json
import os
import sys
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
    _canonical_hash as canonical_hash,
    _current_runtime_sources,
    HELPER_SOURCES,
    INTEGRATION_HELPER,
    PARITY_REPORT_VERSION,
    PARITY_RUN_TOOL,
    TRANSITION_HELPER,
    parse_helper_tsv,
)
from training.run_record import build_run_record


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


REPO = Path(__file__).resolve().parents[2]
HEADER = "record_type\tkey\tvalue\tunit\tstatus\tdetails"
IDENTITY = "b" * 64


def helper_build(helper, build_type="Release", identity=IDENTITY):
    return {"helper": helper, "build_type": build_type, "build_identity": identity,
            "compiler": "clang test",
            "runtime_sources_sha256": canonical_hash(_current_runtime_sources()),
            "runtime_sources_current": True,
            "helper_source_sha256": sha(REPO / HELPER_SOURCES[helper]),
            "helper_source_current": True}


def metadata_rows(helper, network, build_type="Release", identity=IDENTITY,
                  helper_sha=None, runtime=None):
    runtime = _current_runtime_sources() if runtime is None else runtime
    rows = [("helper", helper), ("build_type", build_type), ("build_identity", identity),
            ("compiler", "clang test"),
            ("runtime_sources", "".join(f"{path}:{digest};" for path, digest in runtime.items())),
            ("helper_source_sha256", helper_sha or sha(REPO / HELPER_SOURCES[helper])),
            ("network_path", str(network))]
    return [f"metadata\t{key}\t{value}\tid\tpass\t" for key, value in rows]


FAKE_INTEGRATION = r'''
import json, sys
config = json.loads(CONFIG)
network, cases, float_tolerance, integer_tolerance = sys.argv[1:5]
print("record_type\tkey\tvalue\tunit\tstatus\tdetails")
for line in config["metadata"]:
    print(line)
print(f"metadata\tfloat_tolerance\t{float(float_tolerance):.9f}\truntime_units\tpass\t")
print(f"metadata\tinteger_tolerance\t{float(integer_tolerance):.9f}\truntime_units\tpass\t")
print("acceptance\tcorrupt_payload_rejected\t1\tbool\tpass\t")
drift, count, worst = config["drift"], 0, 0.0
claimed = config.get("claim_pass", False)
for line in open(cases, encoding="utf-8"):
    expected = float(line.split("\t")[0])
    count += 1
    actual = expected + drift
    ok = abs(drift) <= float(float_tolerance) or claimed
    worst = max(worst, abs(drift))
    print(f"case\t{count}\t{actual:.9f}\truntime_units\t{'pass' if ok else 'fail'}\t"
          f"line={count};expected={expected:.9f};integer={expected:.9f};"
          f"float_drift={abs(drift):.9f};integer_drift=0.000000000")
failures = 0 if abs(drift) <= float(float_tolerance) or claimed else count
print(f"measurement\tcase_count\t{count}\tcases\tpass\t")
print(f"measurement\tfloat_failure_count\t{failures}\tcases\t{'pass' if not failures else 'fail'}\t")
print("measurement\tinteger_failure_count\t0\tcases\tpass\t")
print(f"measurement\tmax_float_drift\t{worst:.9f}\truntime_units\t{'pass' if not failures else 'fail'}\t")
print("measurement\tmax_integer_drift\t0.000000000\truntime_units\tpass\t")
print(f"acceptance\tcandidate_float_parity\t{0 if failures else 1}\tbool\t{'fail' if failures else 'pass'}\t")
print("acceptance\tcandidate_integer_parity\t1\tbool\tpass\t")
sys.exit(1 if failures else 0)
'''


FAKE_TRANSITION = r'''
import json, sys
config = json.loads(CONFIG)
sys.stdout.write(config["stdout"])
sys.exit(config["returncode"])
'''


def write_helper(path, body, config):
    path.write_text(f"#!{sys.executable}\nCONFIG = {json.dumps(json.dumps(config))}\n{body}",
                    encoding="utf-8")
    os.chmod(path, 0o755)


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
        self.engine = self.root / "engine"
        self.engine.write_bytes(b"engine")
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
            "parity_report_version": PARITY_REPORT_VERSION,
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
            "integration": {"returncode": 0, "status": "passed", "network_sha256": sha(self.network),
                            "cases_sha256": "c" * 64, "case_count": 2,
                            "float_failure_count": 0, "integer_failure_count": 0,
                            "measured_max_float_drift_runtime_units": 0.25,
                            "measured_max_integer_drift_runtime_units": 0.5,
                            "float_tolerance_runtime_units": FLOAT_TOLERANCE,
                            "integer_tolerance_runtime_units": INTEGER_TOLERANCE,
                            "corrupt_payload_rejected": True},
            "transition": {"returncode": 0, "status": "passed", "network_sha256": sha(self.network),
                           "candidate_search_rebuild_parity": True, "failed_records": []},
            "engine": {"path": str(self.engine.resolve()), "sha256": sha(self.engine),
                       "activation": {"status": "confirmed", "evaluator": "nnue",
                                      "network_sha256": sha(self.network),
                                      "build_type": "Release", "build_identity": IDENTITY}},
            "build": {"integration": helper_build(INTEGRATION_HELPER),
                      "transition": helper_build(TRANSITION_HELPER),
                      "engine": {"build_type": "Release", "build_identity": IDENTITY},
                      "runtime_sources_sha256": canonical_hash(_current_runtime_sources()),
                      "build_type": "Release", "optimized": True, "consistent": True,
                      "failures": []},
            "tool": {"path": str(Path(__file__).resolve().parents[1] / "nnue" / "parity.py"),
                     "sha256": _sha256(Path(__file__).resolve().parents[1] / "nnue" / "parity.py")},
            "position_set": {"path": str(POSITION_SET.resolve()), "sha256": _sha256(POSITION_SET),
                             "case_count": 2, "selected_case_ids": ["a", "b"]},
            "source_closure": _source_closure(),
            "run_record": build_run_record(
                tool=PARITY_RUN_TOOL, config={"fixture_test": True},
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
            engine_binary=self.engine,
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


    def test_rejects_superseded_v1_report_schema(self):
        self.value["parity_report_version"] = 1
        self.save_report()
        with self.assertRaisesRegex(ValueError, "unsupported parity report schema"):
            verify_parity_report(self.report, self.manifest)

    def test_campaign_evidence_requires_optimized_engine_and_helper_build(self):
        for name in ("integration", "transition"):
            self.value["build"][name]["build_type"] = "Debug"
        self.value["engine"]["activation"]["build_type"] = "Debug"
        self.save_report()
        with self.assertRaisesRegex(ValueError, "optimized build"):
            verify_parity_report(self.report, self.manifest)
        result = verify_parity_report(self.report, self.manifest, require_optimized=False)
        self.assertEqual(result["status"], "passed")

        self.value["engine"] = None
        self.save_report()
        with self.assertRaisesRegex(ValueError, "engine build identity"):
            verify_parity_report(self.report, self.manifest)

    def test_rejects_mixed_debug_release_helpers_and_engine_mismatch(self):
        self.value["build"]["transition"]["build_type"] = "Debug"
        self.save_report()
        with self.assertRaisesRegex(ValueError, "mixes engine and helper"):
            verify_parity_report(self.report, self.manifest)

        self.value["build"]["transition"]["build_type"] = "Release"
        self.value["engine"]["activation"]["build_identity"] = "d" * 64
        self.save_report()
        with self.assertRaisesRegex(ValueError, "mixes engine and helper"):
            verify_parity_report(self.report, self.manifest)

    def test_rejects_stale_helper_and_cpp_sources_without_rebuild(self):
        self.value["build"]["integration"]["helper_source_sha256"] = "0" * 64
        self.save_report()
        with self.assertRaisesRegex(ValueError, "integration helper source is stale"):
            verify_parity_report(self.report, self.manifest)

        self.value["build"]["integration"] = helper_build(INTEGRATION_HELPER)
        self.value["build"]["transition"]["runtime_sources_sha256"] = "0" * 64
        self.save_report()
        with self.assertRaisesRegex(ValueError, "stale C\\+\\+ runtime sources"):
            verify_parity_report(self.report, self.manifest)

        self.value["build"]["transition"] = helper_build(TRANSITION_HELPER)
        self.value["source_closure"]["cpp"]["src/nnue/nnue.cpp"] = "0" * 64
        self.save_report()
        with self.assertRaisesRegex(ValueError, "C\\+\\+ runtime/helper source closure is stale"):
            verify_parity_report(self.report, self.manifest)

        self.value["source_closure"] = _source_closure()
        self.value["build"]["consistent"] = False
        self.save_report()
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            verify_parity_report(self.report, self.manifest)

    def test_rejects_missing_or_excess_measured_drift_and_counts(self):
        self.value["integration"]["measured_max_float_drift_runtime_units"] = None
        self.save_report()
        with self.assertRaisesRegex(ValueError, "measured float/integer drift"):
            verify_parity_report(self.report, self.manifest)

        self.value["integration"]["measured_max_float_drift_runtime_units"] = 0.25
        self.value["integration"]["measured_max_integer_drift_runtime_units"] = 2.5
        self.save_report()
        with self.assertRaisesRegex(ValueError, "integer drift"):
            verify_parity_report(self.report, self.manifest)

        self.value["integration"]["measured_max_integer_drift_runtime_units"] = 0.5
        self.value["integration"]["case_count"] = 1
        self.save_report()
        with self.assertRaisesRegex(ValueError, "coverage counts"):
            verify_parity_report(self.report, self.manifest)


class HelperTsvTest(unittest.TestCase):
    def test_parses_exact_schema(self):
        records = parse_helper_tsv(HEADER + "\nacceptance\tx\t1\tbool\tpass\tok\n")
        self.assertEqual(records[("acceptance", "x")]["details"], "ok")

    def test_rejects_malformed_duplicate_and_conflicting_records(self):
        cases = {
            "header": "record_type\tkey\nacceptance\tx\t1\tbool\tpass\t\n",
            "malformed": HEADER + "\nacceptance\tx\t1\tbool\tpass\n",
            "malformed ": HEADER + "\nbogus\tx\t1\tbool\tpass\t\n",
            "malformed  ": HEADER + "\nacceptance\tx\t1\tbool\tok\t\n",
            "malformed   ": HEADER + "\n\nacceptance\tx\t1\tbool\tpass\t\n",
            "duplicate": HEADER + "\nacceptance\tx\t1\tbool\tpass\t\nacceptance\tx\t1\tbool\tpass\t\n",
            "conflicting": HEADER + "\nacceptance\tx\t1\tbool\tfail\t\n",
        }
        for message, text in cases.items():
            with self.subTest(message=message):
                with self.assertRaisesRegex(ValueError, message.strip()):
                    parse_helper_tsv(text)
        with self.assertRaisesRegex(ValueError, "no TSV"):
            parse_helper_tsv("")


class RunParityHelperEvidenceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        root = Path(cls.temp.name)
        torch.manual_seed(2)
        model = NnueModel(accumulator_size=4, hidden_size=4)
        dataset = root / "dataset.json"
        dataset.write_text('{"score_contract":{"target_scale":0.01}}\n')
        config = {"feature_count": 40960, "accumulator_size": 4, "hidden_size": 4, "seed": 2}
        cls.checkpoint = root / "checkpoint.pt"
        torch.save({"state_dict": model.state_dict(), "config": config,
                    "dataset_manifest_sha256": sha(dataset),
                    "metadata": {"dataset_manifest": {"path": dataset.name, "sha256": sha(dataset)}}},
                   cls.checkpoint)
        cls.network = (root / "network.nnue").resolve()
        cls.manifest = root / "manifest.json"
        export_checkpoint(cls.checkpoint, cls.network, cls.manifest,
                          transformer_scale=0.001, dense_scale=0.001, output_scale=100.0)

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def setUp(self):
        self.work = tempfile.TemporaryDirectory()
        self.root = Path(self.work.name)

    def tearDown(self):
        self.work.cleanup()

    def transition_stdout(self, *rows, **metadata):
        return "\n".join([HEADER, *metadata_rows(TRANSITION_HELPER, self.network, **metadata),
                          *rows]) + "\n"

    def run_with(self, *, drift=0.25, claim_pass=False, integration_metadata=None,
                 transition_stdout=None, transition_returncode=0):
        integration, transition = self.root / "integration", self.root / "transition"
        write_helper(integration, FAKE_INTEGRATION, {
            "drift": drift, "claim_pass": claim_pass,
            "metadata": metadata_rows(INTEGRATION_HELPER, self.network, **(integration_metadata or {}))})
        if transition_stdout is None:
            transition_stdout = self.transition_stdout(
                "acceptance\tcandidate_search_rebuild_parity\t1\tbool\tpass\t")
        write_helper(transition, FAKE_TRANSITION,
                     {"stdout": transition_stdout, "returncode": transition_returncode})
        return run_parity(self.checkpoint, self.network, self.manifest, integration,
                          transition, self.root / "report.json")

    def test_matching_helpers_record_measured_drift_and_case_counts(self):
        report = self.run_with()
        integration = report["integration"]
        self.assertEqual(integration["status"], "passed", integration.get("failure"))
        self.assertEqual(report["transition"]["status"], "passed")
        self.assertTrue(report["transition"]["candidate_search_rebuild_parity"])
        self.assertEqual(integration["case_count"], report["position_set"]["case_count"])
        self.assertAlmostEqual(integration["measured_max_float_drift_runtime_units"], 0.25, places=6)
        self.assertAlmostEqual(integration["measured_max_integer_drift_runtime_units"], 0.0, places=6)
        self.assertEqual(integration["network_sha256"], sha(self.network))
        self.assertIn("cpp_float_score", report["position_set"]["cases"][0])
        self.assertTrue(report["build"]["consistent"], report["build"]["failures"])
        self.assertTrue(report["build"]["optimized"])
        self.assertIn("src/nnue/nnue.cpp", report["source_closure"]["cpp"])
        self.assertEqual(report["tolerances"], {"quantization_runtime_units": 1.0,
                                                "float_runtime_units": 1.0,
                                                "integer_runtime_units": 2.0})

    def test_unrelated_pass_cannot_override_failed_candidate_row_with_exit_zero(self):
        stdout = self.transition_stdout(
            "acceptance\tcandidate_search_rebuild_parity\t0\tbool\tfail\t",
            "acceptance\tsearch_integrated_incremental\t1\tbool\tpass\t")
        report = self.run_with(transition_stdout=stdout, transition_returncode=0)
        self.assertEqual(report["transition"]["status"], "failed")
        self.assertFalse(report["transition"]["candidate_search_rebuild_parity"])
        self.assertEqual(report["status"], "failed")

    def test_missing_or_duplicate_candidate_row_fails(self):
        missing = self.transition_stdout(
            "acceptance\tsearch_integrated_incremental\t1\tbool\tpass\t")
        report = self.run_with(transition_stdout=missing)
        self.assertEqual(report["transition"]["status"], "failed")
        self.assertIn("missing required acceptance record", report["transition"]["failure"])
        row = "acceptance\tcandidate_search_rebuild_parity\t1\tbool\tpass\t"
        report = self.run_with(transition_stdout=self.transition_stdout(row, row))
        self.assertIn("duplicate", report["transition"]["failure"])

    def test_excess_drift_fails_even_when_helper_claims_pass(self):
        report = self.run_with(drift=1.5, claim_pass=True)
        self.assertEqual(report["integration"]["status"], "failed")
        self.assertIn("conflicts", report["integration"]["failure"])
        report = self.run_with(drift=1.5)
        self.assertEqual(report["integration"]["status"], "failed")
        self.assertAlmostEqual(report["integration"]["measured_max_float_drift_runtime_units"], 1.5, places=6)
        self.assertEqual(report["integration"]["float_failure_count"],
                         report["integration"]["case_count"])

    def test_mixed_or_stale_helper_builds_fail(self):
        report = self.run_with(integration_metadata={"build_type": "Debug"})
        self.assertFalse(report["build"]["consistent"])
        self.assertEqual(report["status"], "failed")

        report = self.run_with(integration_metadata={"identity": "e" * 64})
        self.assertFalse(report["build"]["consistent"])

        report = self.run_with(integration_metadata={"helper_sha": "0" * 64})
        self.assertIn("stale helper source", " ".join(report["build"]["failures"]))
        self.assertEqual(report["status"], "failed")

        stale = dict(_current_runtime_sources())
        stale["src/nnue/nnue.cpp"] = "0" * 64
        report = self.run_with(integration_metadata={"runtime": stale})
        self.assertIn("stale C++ runtime sources", " ".join(report["build"]["failures"]))
        self.assertEqual(report["status"], "failed")


if __name__ == "__main__":
    unittest.main()
