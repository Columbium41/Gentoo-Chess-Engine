import hashlib
import json
import struct
import tempfile
import unittest
from pathlib import Path

from training.nnue.export import _load_checkpoint, _training_metadata, export_checkpoint

try:
    import torch
except ModuleNotFoundError:
    torch = None
from training.nnue.format import (
    FEATURE_LAYOUT_ID,
    HEADER_SIZE,
    MAGIC,
    quantize,
    read_header,
)
from training.nnue.network_manifest import verify_network_manifest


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
    @unittest.skipUnless(torch is not None, "PyTorch is not installed")
    def test_load_checkpoint_folds_factorizer_into_v1_state(self):
        from training.nnue.model import NnueModel

        with tempfile.TemporaryDirectory() as directory:
            model = NnueModel(40960, 4, 2, factorizer=True)
            with torch.no_grad():
                model.factor_transformer.weight.fill_(0.25)
            path = Path(directory) / "factored.pt"
            torch.save({"model_state_dict": model.state_dict(),
                        "config": {"feature_count": 40960, "accumulator_size": 4,
                                   "hidden_size": 2, "factorizer": True}}, path)
            state, _ = _load_checkpoint(path)
            self.assertNotIn("factor_transformer.weight", state)
            for key in ("white_transformer.weight", "black_transformer.weight"):
                expected = model.state_dict()[key] + 0.25
                self.assertTrue(torch.allclose(torch.as_tensor(state[key]), expected,
                                               rtol=0.0, atol=1e-7), key)

    def test_historical_dataset_reference_is_hash_anchored_to_repo_root(self):
        checkpoint = Path(__file__).resolve().parents[2] / "checkpoints/nnue-generalization-small/epoch-001.pt"
        import torch
        value = torch.load(checkpoint, map_location="cpu", weights_only=False)
        metadata = dict(value["metadata"])
        metadata["training_config"] = value["config"]
        metadata["dataset_manifest_sha256"] = value["dataset_manifest_sha256"]
        with tempfile.TemporaryDirectory() as directory:
            previous = Path.cwd()
            try:
                import os
                os.chdir(directory)
                saved = _training_metadata(metadata, checkpoint.parent)
            finally:
                os.chdir(previous)
        expected = (Path(__file__).resolve().parents[2] / "data/nnue-generalization/dataset.manifest.json").resolve()
        self.assertEqual(Path(saved["dataset_manifest"]["path"]), expected)
        self.assertEqual(saved["dataset_manifest"]["sha256"], value["dataset_manifest_sha256"])

        metadata["dataset_manifest_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "available to verify its target scale"):
            _training_metadata(metadata, checkpoint.parent)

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
            dataset.write_text(
                json.dumps({"score_contract": {"target_scale": 0.01}}) + "\n",
                encoding="utf-8",
            )
            config.write_text('{"seed": 7}\n', encoding="utf-8")
            training_config = {"seed": 7, "epochs": 3, "batch_size": 8,
                               "feature_count": 40960, "accumulator_size": 4,
                               "hidden_size": 2}
            dataset_hash = hashlib.sha256(dataset.read_bytes()).hexdigest()
            checkpoint.write_text(
                json.dumps(
                    {
                        "state_dict": fixture_state_dict(),
                        "config": training_config,
                        "dataset_manifest_sha256": dataset_hash,
                        "metadata": {
                            "dataset_manifest": {
                                "path": dataset.name,
                                "sha256": dataset_hash,
                            },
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
            self.assertEqual(saved["manifest_version"], 1)
            self.assertEqual(saved["kind"], "nnue-candidate")
            self.assertEqual(saved["feature_layout_id"], FEATURE_LAYOUT_ID)
            self.assertEqual(
                saved["output_units"], "normalized_evaluator_units"
            )
            self.assertEqual(saved["score_contract"]["perspective"], "side_to_move")
            self.assertEqual(saved["score_contract"]["teacher_target_scale"], 0.01)
            self.assertEqual(saved["score_contract"]["uci_cp_conversion"], "none")
            self.assertEqual(saved["architecture"]["feature_count"], 40960)
            self.assertEqual(saved["output_scale"], 100.0)
            self.assertEqual(saved["training"]["config"], training_config)
            self.assertEqual(
                saved["training"]["config_sha256"],
                hashlib.sha256(
                    json.dumps(
                        training_config,
                        sort_keys=True,
                        separators=(",", ":"),
                    ).encode("utf-8")
                ).hexdigest(),
            )
            self.assertEqual(
                saved["training"]["dataset_manifest_sha256"], dataset_hash
            )
            self.assertEqual(
                saved["dataset_manifest"]["sha256"],
                dataset_hash,
            )
            self.assertEqual(
                saved["config_manifest"]["sha256"],
                hashlib.sha256(config.read_bytes()).hexdigest(),
            )
            self.assertEqual(
                saved["network"]["sha256"],
                hashlib.sha256(output.read_bytes()).hexdigest(),
            )
            verified = verify_network_manifest(output, manifest)
            self.assertEqual(verified["network"]["sha256"], saved["network"]["sha256"])

            dataset_bytes = dataset.read_bytes()
            dataset.write_text('{"score_contract":{"target_scale":0.01},"changed":true}\n')
            with self.assertRaisesRegex(ValueError, "dataset_manifest checksum"):
                verify_network_manifest(output, manifest)
            dataset.write_bytes(dataset_bytes)

            corrupted = bytearray(output.read_bytes())
            corrupted[-1] ^= 1
            output.write_bytes(corrupted)
            with self.assertRaisesRegex(ValueError, "network checksum"):
                verify_network_manifest(output, manifest)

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

    def test_export_rejects_checkpoint_without_training_provenance(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "checkpoint.json"
            output = root / "candidate.nnue"
            checkpoint.write_text(
                json.dumps({"state_dict": fixture_state_dict()}), encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "training config"):
                export_checkpoint(
                    checkpoint,
                    output,
                    root / "candidate.manifest.json",
                    transformer_scale=0.25,
                    dense_scale=0.25,
                    output_scale=100.0,
                )
            self.assertFalse(output.exists())

    def test_export_rejects_dataset_target_scale_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = root / "dataset.json"
            dataset.write_text(
                '{"score_contract":{"target_scale":0.01}}\n', encoding="utf-8"
            )
            digest = hashlib.sha256(dataset.read_bytes()).hexdigest()
            checkpoint = root / "checkpoint.json"
            checkpoint.write_text(json.dumps({
                "state_dict": fixture_state_dict(),
                "config": {"seed": 7, "feature_count": 40960,
                           "accumulator_size": 4, "hidden_size": 2},
                "dataset_manifest_sha256": digest,
                "metadata": {"dataset_manifest": {"path": dataset.name, "sha256": digest}},
            }), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "target scale"):
                export_checkpoint(
                    checkpoint, root / "candidate.nnue", root / "candidate.json",
                    transformer_scale=0.25, dense_scale=0.25, output_scale=50.0,
                )

    def test_export_rejects_output_alias_of_checkpoint_without_overwriting(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "checkpoint.json"
            original = json.dumps({"state_dict": fixture_state_dict()}).encode()
            checkpoint.write_bytes(original)
            with self.assertRaisesRegex(ValueError, "collid"):
                export_checkpoint(
                    checkpoint, root / "." / "checkpoint.json", root / "manifest.json",
                    transformer_scale=0.25, dense_scale=0.25, output_scale=100.0,
                )
            self.assertEqual(checkpoint.read_bytes(), original)

    def test_export_rejects_symlink_alias_of_input(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "checkpoint.json"
            checkpoint.write_text("{}\n", encoding="utf-8")
            alias = root / "checkpoint-alias.json"
            alias.symlink_to(checkpoint)
            with self.assertRaisesRegex(ValueError, "collid"):
                export_checkpoint(
                    checkpoint, alias, root / "manifest.json",
                    transformer_scale=0.25, dense_scale=0.25, output_scale=100.0,
                )
            self.assertEqual(checkpoint.read_text(encoding="utf-8"), "{}\n")

    def _provenance_fixture(self, root):
        labels, membership = root / "labels.jsonl", root / "membership.json"
        labels.write_bytes(b"labels\n")
        membership.write_bytes(b"membership\n")
        dataset = root / "dataset.json"
        dataset.write_text(json.dumps({
            "score_contract": {"target_scale": 0.01},
            "inputs": {"labeled_positions": {"path": "labels.jsonl", "sha256": "0" * 64}},
            "split_membership": {"path": "membership.json", "sha256": "0" * 64}}))
        digest = hashlib.sha256(dataset.read_bytes()).hexdigest()
        checkpoint = root / "checkpoint.json"
        checkpoint.write_text(json.dumps({
            "state_dict": fixture_state_dict(),
            "config": {"seed": 7, "feature_count": 40960, "accumulator_size": 4, "hidden_size": 2},
            "dataset_manifest_sha256": digest,
            "metadata": {"dataset_manifest": {"path": dataset.name, "sha256": digest}}}))
        return checkpoint, dataset, labels, membership

    def test_export_rejects_transitive_input_destinations(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint, dataset, labels, membership = self._provenance_fixture(root)
            (root / "link.json").symlink_to(membership)
            before = {path: path.read_bytes() for path in (checkpoint, dataset, labels, membership)}
            cases = (
                (membership, root / "ok.json"),                       # payload over membership
                (root / "ok.nnue", labels),                            # sidecar over labeled source
                (root / "sub" / ".." / "labels.jsonl", root / "ok.json"),  # relative path
                (root / "ok.nnue", root / "link.json"),                # symlink to membership
                (root / "ok.nnue", dataset),                           # dataset manifest
            )
            for output, manifest in cases:
                with self.subTest(output=str(output), manifest=str(manifest)):
                    with self.assertRaisesRegex(ValueError, "collid"):
                        export_checkpoint(checkpoint, output, manifest, transformer_scale=0.25,
                                          dense_scale=0.25, output_scale=100.0)
                    for path, data in before.items():
                        self.assertEqual(path.read_bytes(), data)
            self.assertFalse((root / "ok.nnue").exists())
            self.assertFalse((root / "ok.json").exists())

    def test_export_publishes_when_outputs_are_distinct_from_transitive_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint, dataset, labels, membership = self._provenance_fixture(root)
            export_checkpoint(checkpoint, root / "ok.nnue", root / "ok.json",
                              transformer_scale=0.25, dense_scale=0.25, output_scale=100.0)
            self.assertTrue((root / "ok.nnue").is_file())
            self.assertEqual(labels.read_bytes(), b"labels\n")

    def test_export_rejects_changed_local_dataset_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = root / "dataset.json"
            dataset.write_text('{"score_contract":{"target_scale":0.01}}\n')
            digest = hashlib.sha256(dataset.read_bytes()).hexdigest()
            checkpoint = root / "checkpoint.json"
            checkpoint.write_text(json.dumps({
                "state_dict": fixture_state_dict(),
                "config": {"seed": 7, "feature_count": 40960,
                           "accumulator_size": 4, "hidden_size": 2},
                "dataset_manifest_sha256": digest,
                "metadata": {"dataset_manifest": {"path": dataset.name, "sha256": digest}},
            }))
            dataset.write_text('{"score_contract":{"target_scale":0.01},"changed":true}\n')
            with self.assertRaisesRegex(ValueError, "does not match file"):
                export_checkpoint(
                    checkpoint, root / "candidate.nnue", root / "candidate.json",
                    transformer_scale=0.25, dense_scale=0.25, output_scale=100.0,
                )

    def test_manifest_rejects_missing_score_contract_fields(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / "checkpoint.json"
            dataset = root / "dataset.json"
            dataset.write_text('{"score_contract":{"target_scale":0.01}}\n')
            digest = hashlib.sha256(dataset.read_bytes()).hexdigest()
            checkpoint.write_text(json.dumps({
                "state_dict": fixture_state_dict(),
                "config": {"seed": 7, "feature_count": 40960,
                           "accumulator_size": 4, "hidden_size": 2},
                "dataset_manifest_sha256": digest,
                "metadata": {"dataset_manifest": {"path": dataset.name, "sha256": digest}},
            }))
            network, manifest = root / "candidate.nnue", root / "candidate.json"
            export_checkpoint(checkpoint, network, manifest,
                              transformer_scale=0.25, dense_scale=0.25, output_scale=100.0)
            value = json.loads(manifest.read_text())
            del value["score_contract"]["runtime_score_units"]
            manifest.write_text(json.dumps(value))
            with self.assertRaisesRegex(ValueError, "score contract"):
                verify_network_manifest(network, manifest)

    def test_manifest_fixture_compatibility_requires_explicit_opt_in(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = root / "dataset.json"
            dataset.write_text('{"score_contract":{"target_scale":0.01}}\n')
            digest = hashlib.sha256(dataset.read_bytes()).hexdigest()
            checkpoint = root / "checkpoint.json"
            checkpoint.write_text(json.dumps({
                "state_dict": fixture_state_dict(),
                "config": {"seed": 7, "feature_count": 40960,
                           "accumulator_size": 4, "hidden_size": 2},
                "dataset_manifest_sha256": digest,
                "metadata": {"dataset_manifest": {"path": dataset.name, "sha256": digest}},
            }))
            network, manifest = root / "candidate.nnue", root / "candidate.json"
            export_checkpoint(checkpoint, network, manifest,
                              transformer_scale=0.25, dense_scale=0.25, output_scale=100.0)
            value = json.loads(manifest.read_text())
            value["compatibility"] = "fixture-v1"
            value["score_contract"].pop("runtime_score_units")
            value["format"].pop("payload_order")
            value["format"].pop("quantization_bits")
            value["architecture"].pop("layers")
            value["training"]["config"].pop("feature_count")
            value["training"]["config"].pop("accumulator_size")
            value["training"]["config"].pop("hidden_size")
            from training.nnue.export import _sha256_json
            value["training"]["config_sha256"] = _sha256_json(value["training"]["config"])
            manifest.write_text(json.dumps(value))
            with self.assertRaisesRegex(ValueError, "allow_fixture"):
                verify_network_manifest(network, manifest)
            verify_network_manifest(network, manifest, allow_fixture=True)


if __name__ == "__main__":
    unittest.main()
