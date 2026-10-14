import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import chess

try:
    import torch
except ModuleNotFoundError:
    torch = None

from training.nnue.manifest import prepare_dataset
from training.nnue.dataset import read_dataset
from training.nnue.sample_positions import zobrist_key

if torch is not None:
    from training.nnue import train as train_module
    from training.nnue import validate as validate_module
    from training.nnue.model import NnueModel
    from training.nnue.train import train_model
    from training.nnue.validate import validate_model


def fixture(root, *, target_overrides=None):
    positions = []
    for game_id, pawn_square, target, source in (
        ("a", chess.A2, 0.4, 1),
        ("b", chess.B2, -0.4, 2),
        ("c", chess.C2, 0.7, 1),
        ("d", chess.D2, -0.7, 2),
    ):
        target = (target_overrides or {}).get(game_id, target)
        endgame = chess.Board(None)
        endgame.set_piece_at(chess.E1, chess.Piece(chess.KING, chess.WHITE))
        endgame.set_piece_at(chess.E8, chess.Piece(chess.KING, chess.BLACK))
        endgame.set_piece_at(pawn_square, chess.Piece(chess.PAWN, chess.WHITE))
        opening = chess.Board()
        opening.push(chess.Move(pawn_square, pawn_square + 16))
        for board, phase in ((endgame, "endgame"), (opening, "opening")):
            positions.append({
                "game_id": game_id,
                "fen": board.fen(en_passant="fen"),
                "ply": 1,
                "zobrist": zobrist_key(board),
                "source": source,
                "phase": phase,
                "target": target,
                "target_scale": 0.01,
            })
    labels = root / "labels.jsonl"
    labels.write_text("".join(json.dumps(p) + "\n" for p in positions))
    contract = {
        "perspective": "side_to_move",
        "target_units": "normalized_evaluator_units",
        "target_scale": 0.01,
    }
    provenance = root / "provenance.json"
    provenance.write_text(json.dumps({
        "output_sha256": hashlib.sha256(labels.read_bytes()).hexdigest(),
        "record_count": len(positions),
        "teacher": {"identity": {"name": "fixture"}, "score_contract": contract},
        "score_contract": contract,
    }))
    train, validation, manifest = (root / name for name in
                                   ("train.nnd", "validation.nnd", "manifest.json"))
    prepare_dataset(labels, provenance, train, validation, manifest,
                    validation_fraction=0.25, seed=3)
    return train, validation, manifest


@unittest.skipUnless(torch is not None, "PyTorch is not installed")
class TrainTest(unittest.TestCase):
    def test_weighted_objective_emphasizes_decisive_score_errors(self):
        predictions = torch.tensor([0.0, 0.1, -0.1], dtype=torch.float32)
        targets = torch.tensor([0.1, 0.5, -0.5], dtype=torch.float32)

        uniform_loss = train_module._training_loss(
            predictions, targets, decisive_threshold=0.25, decisive_weight=1.0
        )
        decisive_weighted_loss = train_module._training_loss(
            predictions, targets, decisive_threshold=0.25, decisive_weight=2.0
        )

        self.assertAlmostEqual(uniform_loss.item(), 0.11, places=6)
        self.assertAlmostEqual(decisive_weighted_loss.item(), 0.21666667, places=6)

    def test_train_metrics_are_recorded_per_epoch_when_requested(self):
        with tempfile.TemporaryDirectory() as directory:
            train, validation, manifest = fixture(Path(directory))
            report = train_model(
                train, validation, manifest, Path(directory) / "model.pt",
                epochs=2, batch_size=3, seed=5, accumulator_size=4, hidden_size=8,
                allow_fixture=True, track_train_metrics=True,
            )
            self.assertEqual([entry["epoch"] for entry in report["history"]], [1, 2])
            for entry in report["history"]:
                self.assertIn("mse", entry["train"])
                self.assertIn("sign_accuracy", entry["train"])

    def test_train_metrics_are_absent_by_default_and_config_is_unchanged(self):
        with tempfile.TemporaryDirectory() as directory:
            train, validation, manifest = fixture(Path(directory))
            checkpoint = Path(directory) / "model.pt"
            report = train_model(
                train, validation, manifest, checkpoint,
                epochs=1, batch_size=3, seed=5, accumulator_size=4, hidden_size=8,
                allow_fixture=True,
            )
            self.assertNotIn("train", report["history"][0])
            saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
            for key in ("track_train_metrics", "tied_perspectives", "factorizer",
                        "weight_decay"):
                self.assertNotIn(key, saved["config"])

    def test_tied_perspectives_are_recorded_and_validated(self):
        with tempfile.TemporaryDirectory() as directory:
            train, validation, manifest = fixture(Path(directory))
            checkpoint = Path(directory) / "model.pt"
            report = train_model(
                train, validation, manifest, checkpoint,
                epochs=1, batch_size=3, seed=5, accumulator_size=4, hidden_size=8,
                allow_fixture=True, tied_perspectives=True,
            )
            saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
            self.assertTrue(saved["config"]["tied_perspectives"])
            state = saved["model_state_dict"]
            self.assertTrue(torch.equal(state["white_transformer.weight"],
                                        state["black_transformer.weight"]))
            self.assertIn("mse", report["validation"])

    def test_factorizer_is_recorded_and_validated(self):
        with tempfile.TemporaryDirectory() as directory:
            train, validation, manifest = fixture(Path(directory))
            checkpoint = Path(directory) / "model.pt"
            report = train_model(
                train, validation, manifest, checkpoint,
                epochs=1, batch_size=3, seed=5, accumulator_size=4, hidden_size=8,
                allow_fixture=True, factorizer=True,
            )
            saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
            self.assertTrue(saved["config"]["factorizer"])
            self.assertIn("factor_transformer.weight", saved["model_state_dict"])
            self.assertIn("mse", report["validation"])

    def test_weight_decay_uses_adamw_and_is_recorded(self):
        with tempfile.TemporaryDirectory() as directory:
            train, validation, manifest = fixture(Path(directory))
            checkpoint = Path(directory) / "model.pt"
            train_model(train, validation, manifest, checkpoint, epochs=1,
                        batch_size=3, seed=5, accumulator_size=4, hidden_size=8,
                        allow_fixture=True, weight_decay=0.01)
            saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
            self.assertEqual(saved["config"]["weight_decay"], 0.01)
            groups = saved["optimizer_state_dict"]["param_groups"]
            self.assertEqual(groups[0]["weight_decay"], 0.01)

    def test_weight_decay_rejects_negative_and_non_finite_values(self):
        with tempfile.TemporaryDirectory() as directory:
            train, validation, manifest = fixture(Path(directory))
            for value in (-0.1, float("nan"), float("inf")):
                with self.subTest(value=value):
                    with self.assertRaisesRegex(ValueError, "weight_decay"):
                        train_model(train, validation, manifest,
                                    Path(directory) / "model.pt", epochs=1,
                                    batch_size=3, accumulator_size=4, hidden_size=8,
                                    allow_fixture=True, weight_decay=value)

    def test_decisive_objective_is_recorded_in_checkpoint_configuration(self):
        with tempfile.TemporaryDirectory() as directory:
            train, validation, manifest = fixture(Path(directory))
            checkpoint = Path(directory) / "model.pt"
            train_model(
                train, validation, manifest, checkpoint, epochs=1, batch_size=3,
                seed=5, accumulator_size=4, hidden_size=8, allow_fixture=True,
                decisive_threshold=0.25, decisive_weight=2.0,
            )

            saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
            self.assertEqual(saved["config"]["decisive_threshold"], 0.25)
            self.assertEqual(saved["config"]["decisive_weight"], 2.0)
            self.assertTrue(saved["config"]["fixture_only"])
            recorded = saved["metadata"]["run_record"]["code"]
            for name in ("features.py", "sample_positions.py", "teacher.py", "spec.py",
                         "run_record.py", "artifacts.py"):
                self.assertTrue(any(path.endswith(name) for path in recorded), name)
            self.assertEqual(saved["metadata"]["validation_identity"]["epoch"],
                             saved["epoch"])
            self.assertEqual(saved["metadata"]["validation_identity"]["count"], 2)
            self.assertEqual(saved["metadata"]["dataset_target_scale"], 0.01)
            self.assertEqual(saved["metadata"]["dataset_score_contract"]["target_scale"],
                             0.01)
            latest = torch.load(checkpoint.with_name("model.latest.pt"),
                                map_location="cpu", weights_only=False)
            self.assertEqual(latest["epoch"], 1)
            self.assertTrue((Path(directory) / "model.metrics.json").exists())
            metrics = json.loads((Path(directory) / "model.metrics.json").read_text())
            self.assertEqual(metrics["checkpoint_sha256"],
                             hashlib.sha256(checkpoint.read_bytes()).hexdigest())
            self.assertEqual(metrics["config_sha256"],
                             saved["metadata"]["validation_identity"]["config_sha256"])
            self.assertEqual(metrics["dataset_manifest_sha256"],
                             saved["dataset_manifest_sha256"])

    def test_decisive_objective_changes_training_updates(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train, validation, manifest = fixture(
                root,
                target_overrides={"a": 0.05, "b": -0.05,
                                  "c": 0.7, "d": -0.7},
            )
            checkpoints = (root / "uniform.pt", root / "decisive.pt")
            for checkpoint, weight in zip(checkpoints, (1.0, 2.0)):
                train_model(
                    train, validation, manifest, checkpoint,
                    epochs=1, batch_size=3, seed=5,
                    accumulator_size=4, hidden_size=8, allow_fixture=True,
                    decisive_threshold=0.25, decisive_weight=weight,
                )

            uniform = torch.load(checkpoints[0], map_location="cpu",
                                 weights_only=False)["model_state_dict"]
            decisive = torch.load(checkpoints[1], map_location="cpu",
                                  weights_only=False)["model_state_dict"]
            self.assertTrue(any(not torch.equal(uniform[name], decisive[name])
                                for name in uniform))

    def test_invalid_decisive_objective_is_rejected_before_checkpoint_creation(self):
        with tempfile.TemporaryDirectory() as directory:
            train, validation, manifest = fixture(Path(directory))
            checkpoint = Path(directory) / "model.pt"
            for kwargs in (
                {"decisive_threshold": 0.0, "decisive_weight": 2.0},
                {"decisive_threshold": 0.25, "decisive_weight": 0.5},
            ):
                with self.subTest(kwargs=kwargs):
                    with self.assertRaisesRegex(ValueError, "decisive"):
                        train_model(
                            train, validation, manifest, checkpoint,
                            epochs=1, **kwargs,
                        )
                    self.assertFalse(checkpoint.exists())

    def test_training_and_state_reconstruction_use_cpu_float32(self):
        with tempfile.TemporaryDirectory() as directory:
            train, validation, manifest = fixture(Path(directory))
            checkpoint = Path(directory) / "model.pt"
            previous_dtype = torch.get_default_dtype()
            try:
                torch.set_default_dtype(torch.float64)
                train_model(train, validation, manifest, checkpoint,
                            epochs=1, batch_size=2, seed=5,
                            accumulator_size=4, hidden_size=8, allow_fixture=True)
                saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
                self.assertTrue(all(parameter.dtype == torch.float32
                                    and parameter.device.type == "cpu"
                                    for parameter in saved["model_state_dict"].values()))

                observed = []
                original_predictions = validate_module._predictions

                def observe_model(model, batch):
                    parameter = next(model.parameters())
                    observed.append((parameter.dtype, parameter.device.type))
                    return original_predictions(model, batch)

                with patch.object(validate_module, "_predictions", observe_model):
                    validate_model(validation, saved["model_state_dict"], saved["config"])
                self.assertEqual(observed, [(torch.float32, "cpu")])
            finally:
                torch.set_default_dtype(previous_dtype)

    def test_zero_predictions_do_not_match_nonzero_target_signs(self):
        with tempfile.TemporaryDirectory() as directory:
            train, _, _ = fixture(Path(directory))
            model = NnueModel(accumulator_size=4, hidden_size=8)
            with torch.no_grad():
                for parameter in model.parameters():
                    parameter.zero_()
            result = validate_model(train, model, {"batch_size": 3})
            self.assertEqual(result["sign_accuracy"], 0.0)
            self.assertEqual(result["count"], 6)
            self.assertAlmostEqual(result["mse"], 0.27, places=6)
            self.assertAlmostEqual(result["calibration_error"], 0.7 / 3, places=6)
            self.assertAlmostEqual(result["by_source"]["1"]["mse"], 0.325, places=6)
            self.assertAlmostEqual(result["by_source"]["2"]["mse"], 0.16, places=6)
            self.assertEqual({key: value["count"] for key, value
                              in result["by_phase"].items()},
                             {"opening": 3, "endgame": 3})

    def test_tiny_fixture_overfits_and_reports_validation_groups(self):
        with tempfile.TemporaryDirectory() as directory:
            train, validation, manifest = fixture(Path(directory))
            checkpoint = Path(directory) / "model.pt"
            report = train_model(train, validation, manifest, checkpoint,
                                 epochs=120, batch_size=3, learning_rate=0.005,
                                 seed=7, accumulator_size=4, hidden_size=8,
                                 allow_fixture=True)
            self.assertLess(report["train"]["mse"], 0.02)
            self.assertEqual({record.side_to_move for record in read_dataset(train)}, {0, 1})
            self.assertEqual({record.side_to_move for record in read_dataset(validation)}, {0, 1})
            self.assertEqual(report["validation"]["count"], 2)
            for metric in ("mse", "sign_accuracy", "calibration_error"):
                self.assertIn(metric, report["validation"])
            self.assertTrue(report["validation"]["by_source"])
            self.assertEqual(set(report["validation"]["by_phase"]),
                             {"opening", "endgame"})
            saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
            latest = torch.load(checkpoint.with_name("model.latest.pt"),
                                map_location="cpu", weights_only=False)
            self.assertLess(saved["epoch"], 120)
            self.assertEqual(latest["epoch"], 120)
            self.assertEqual(saved["metadata"]["selection"]["criterion"], "mse")
            self.assertEqual(saved["config"]["seed"], 7)
            self.assertEqual(saved["dataset_manifest_sha256"],
                             hashlib.sha256(manifest.read_bytes()).hexdigest())
            self.assertIn("optimizer_state_dict", saved)
            self.assertIn("torch_rng_state", saved)
            self.assertEqual(validate_model(validation, saved["model_state_dict"],
                                            saved["config"])["count"], 2)

    def test_resume_matches_uninterrupted_training(self):
        with tempfile.TemporaryDirectory() as directory:
            train, validation, manifest = fixture(Path(directory))
            root = Path(directory)
            kwargs = dict(batch_size=2, learning_rate=0.01, seed=11,
                          accumulator_size=4, hidden_size=8, allow_fixture=True)
            train_model(train, validation, manifest, root / "full.pt",
                        epochs=2, **kwargs)
            train_model(train, validation, manifest, root / "resumed.pt",
                        epochs=1, **kwargs)
            train_model(train, validation, manifest, root / "resumed.pt",
                        epochs=2, resume=True, **kwargs)
            full = torch.load(root / "full.pt", map_location="cpu", weights_only=False)
            resumed = torch.load(root / "resumed.pt", map_location="cpu", weights_only=False)
            for name, value in full["model_state_dict"].items():
                self.assertTrue(torch.equal(value, resumed["model_state_dict"][name]), name)
            self.assertEqual(full["epoch"], resumed["epoch"])

    def test_resume_records_parent_ancestry_and_rejects_incompatible_environment(self):
        with tempfile.TemporaryDirectory() as directory:
            train, validation, manifest = fixture(Path(directory))
            root = Path(directory)
            kwargs = dict(batch_size=2, learning_rate=0.01, seed=11,
                          accumulator_size=4, hidden_size=8, allow_fixture=True)
            checkpoint = root / "anc.pt"
            train_model(train, validation, manifest, checkpoint, epochs=1, **kwargs)
            parent_hash = train_module._sha256(root / "anc.latest.pt")
            train_model(train, validation, manifest, checkpoint, epochs=2,
                        resume=True, **kwargs)
            record = torch.load(root / "anc.latest.pt", map_location="cpu",
                                weights_only=False)["metadata"]["run_record"]
            resume = record["resume"]
            self.assertEqual(resume["parent_checkpoint_sha256"], parent_hash)
            self.assertEqual(resume["start_epoch"], 1)
            self.assertEqual(resume["continuation"], "same_environment")
            self.assertEqual(resume["differences"], [])
            # A changed dependency version is rejected unless declared a new experiment.
            real = train_module.build_run_record

            def changed(**options):
                built = real(**options)
                built["dependencies"] = {**built["dependencies"], "torch": "0.0-other"}
                return built

            with patch.object(train_module, "build_run_record", changed):
                with self.assertRaisesRegex(ValueError, "incompatible continuation"):
                    train_model(train, validation, manifest, checkpoint, epochs=3,
                                resume=True, **kwargs)
                train_model(train, validation, manifest, checkpoint, epochs=3,
                            resume=True, new_experiment=True, **kwargs)
            record = torch.load(root / "anc.latest.pt", map_location="cpu",
                                weights_only=False)["metadata"]["run_record"]
            self.assertEqual(record["resume"]["continuation"], "new_experiment")
            self.assertEqual(record["resume"]["differences"],
                             ["dependencies changed: torch"])
            self.assertEqual(record["resume"]["parent_resume"]["start_epoch"], 1)

    def test_bounded_shuffle_resume_matches_uninterrupted_history(self):
        with tempfile.TemporaryDirectory() as directory:
            train, validation, manifest = fixture(Path(directory))
            root = Path(directory)
            kwargs = dict(batch_size=2, learning_rate=0.01, seed=19,
                          accumulator_size=4, hidden_size=8, ordering="shuffle",
                          shuffle_buffer_size=3, allow_fixture=True)
            train_model(train, validation, manifest, root / "full.pt", epochs=2, **kwargs)
            train_model(train, validation, manifest, root / "resumed.pt", epochs=1, **kwargs)
            train_model(train, validation, manifest, root / "resumed.pt", epochs=2,
                        resume=True, **kwargs)
            full = torch.load(root / "full.latest.pt", map_location="cpu", weights_only=False)
            resumed = torch.load(root / "resumed.latest.pt", map_location="cpu", weights_only=False)
            self.assertEqual(full["history"], resumed["history"])
            self.assertEqual(full["shuffle_rng_state"], resumed["shuffle_rng_state"])
            for name, value in full["model_state_dict"].items():
                self.assertTrue(torch.equal(value, resumed["model_state_dict"][name]), name)

    def test_resume_after_patience_stop_does_not_train_more_epochs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train, validation, manifest = fixture(root)
            kwargs = dict(batch_size=2, learning_rate=0.01, seed=29,
                          accumulator_size=4, hidden_size=8, patience=1,
                          allow_fixture=True)

            def fixed_metrics(*args, **kwargs):
                return {"mse": 1.0, "mae": 1.0}

            with patch.object(train_module, "validate_model", fixed_metrics):
                train_model(train, validation, manifest, root / "complete.pt",
                            epochs=5, **kwargs)
                train_model(train, validation, manifest, root / "resumed.pt",
                            epochs=2, **kwargs)
                train_model(train, validation, manifest, root / "resumed.pt",
                            epochs=5, resume=True, **kwargs)

            complete = torch.load(root / "complete.latest.pt", map_location="cpu",
                                  weights_only=False)
            resumed = torch.load(root / "resumed.latest.pt", map_location="cpu",
                                 weights_only=False)
            selected_complete = torch.load(root / "complete.pt", map_location="cpu",
                                           weights_only=False)
            selected_resumed = torch.load(root / "resumed.pt", map_location="cpu",
                                          weights_only=False)
            self.assertEqual(complete["epoch"], 2)
            self.assertEqual(resumed["epoch"], 2)
            self.assertEqual(complete["history"], resumed["history"])
            self.assertEqual(selected_complete["metadata"]["selection"],
                             selected_resumed["metadata"]["selection"])
            stopping = selected_resumed["metadata"]["selection"]["stopping"]
            self.assertEqual(stopping["epochs_run"], 2)
            self.assertTrue(stopping["stopped_by_patience"])
            for name, value in complete["model_state_dict"].items():
                self.assertTrue(torch.equal(value, resumed["model_state_dict"][name]), name)
            for name, value in selected_complete["model_state_dict"].items():
                self.assertTrue(torch.equal(value, selected_resumed["model_state_dict"][name]), name)

    def test_training_outputs_cannot_alias_manifest_source_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train, validation, manifest = fixture(root)
            payload = json.loads(manifest.read_text())
            input_paths = [
                Path(payload["inputs"]["labeled_positions"]["path"]),
                Path(payload["inputs"]["provenance"]["path"]),
                Path(payload["split_membership"]["path"]),
            ]
            checkpoints = [Path(os.path.relpath(input_paths[0]))]
            for index, source in enumerate(input_paths[1:], 1):
                alias = root / f"input-alias-{index}.pt"
                alias.symlink_to(source)
                checkpoints.append(alias)

            for checkpoint in checkpoints:
                with self.subTest(checkpoint=checkpoint), patch.object(
                    train_module, "verify_split_membership",
                    side_effect=AssertionError("split verification should not start"),
                ):
                    with self.assertRaisesRegex(ValueError, "collides"):
                        train_model(train, validation, manifest, checkpoint, epochs=1)

            for output_name in ("derived.latest.pt", "derived.metrics.json"):
                checkpoint = root / "derived.pt"
                (root / output_name).symlink_to(input_paths[1])
                with self.subTest(output=output_name), patch.object(
                    train_module, "verify_split_membership",
                    side_effect=AssertionError("split verification should not start"),
                ):
                    with self.assertRaisesRegex(ValueError, "collides"):
                        train_model(train, validation, manifest, checkpoint, epochs=1)

    def test_manifest_dataset_paths_must_match_training_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train, validation, manifest = fixture(root)
            payload = json.loads(manifest.read_text())
            payload["outputs"]["train"]["path"] = str(validation)
            manifest.write_text(json.dumps(payload))
            with self.assertRaisesRegex(ValueError, "train dataset path"):
                train_model(train, validation, manifest, root / "model.pt", epochs=1)

    def test_v1_width_bounds_fail_before_dataset_access(self):
        with self.assertRaisesRegex(ValueError, "v1 bounds"):
            train_model("missing-train", "missing-validation", "missing-manifest",
                        "missing-checkpoint", epochs=1, accumulator_size=513)

    def test_unsupported_architecture_pairs_fail_before_dataset_access(self):
        for accumulator_size, hidden_size in ((64, 32), (256, 16), (128, 16), (64, 24),
                                              (512, 24), (384, 32)):
            with self.subTest(accumulator_size=accumulator_size, hidden_size=hidden_size):
                with self.assertRaisesRegex(ValueError, "supported architecture"):
                    train_model(
                        "missing-train", "missing-validation", "missing-manifest",
                        "missing-checkpoint", epochs=1,
                        accumulator_size=accumulator_size, hidden_size=hidden_size,
                    )

    def test_small_training_architecture_requires_fixture_opt_in(self):
        with self.assertRaisesRegex(ValueError, "allow_fixture=True"):
            train_model("missing-train", "missing-validation", "missing-manifest",
                        "missing-checkpoint", epochs=1,
                        accumulator_size=4, hidden_size=8)

    def test_interrupted_run_resumes_from_last_completed_epoch(self):
        with tempfile.TemporaryDirectory() as directory:
            train, validation, manifest = fixture(Path(directory))
            root = Path(directory)
            kwargs = dict(epochs=3, batch_size=2, learning_rate=0.01,
                          seed=11, accumulator_size=4, hidden_size=8,
                          allow_fixture=True)
            train_model(train, validation, manifest, root / "full.pt", **kwargs)

            original_examples = train_module._examples
            epoch_starts = 0

            def interrupt_before_second_epoch(path, batch_size):
                nonlocal epoch_starts
                epoch_starts += 1
                if epoch_starts == 2:
                    raise InterruptedError("simulated interruption")
                return original_examples(path, batch_size)

            checkpoint = root / "interrupted.pt"
            with patch.object(train_module, "_examples", interrupt_before_second_epoch):
                with self.assertRaisesRegex(InterruptedError, "simulated interruption"):
                    train_model(train, validation, manifest, checkpoint, **kwargs)

            partial = torch.load(checkpoint.with_name("interrupted.latest.pt"),
                                 map_location="cpu", weights_only=False)
            self.assertEqual(partial["epoch"], 1)
            train_model(train, validation, manifest, checkpoint, resume=True, **kwargs)
            full = torch.load(root / "full.latest.pt", map_location="cpu", weights_only=False)
            resumed = torch.load(root / "interrupted.latest.pt", map_location="cpu", weights_only=False)
            self.assertEqual(resumed["epoch"], 3)
            self.assertEqual(len(resumed["history"]), 3)
            for name, value in full["model_state_dict"].items():
                self.assertTrue(torch.equal(value, resumed["model_state_dict"][name]), name)

    def test_rejects_incomplete_or_changed_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            train, validation, manifest = fixture(Path(directory))
            checkpoint = Path(directory) / "model.pt"
            original = json.loads(manifest.read_text())
            for section, key in (("split", "train_game_ids_sha256"),
                                 ("split", "seed"),
                                 ("inputs", "provenance")):
                with self.subTest(section=section, key=key):
                    payload = json.loads(json.dumps(original))
                    del payload[section][key]
                    manifest.write_text(json.dumps(payload))
                    with self.assertRaisesRegex(ValueError, "manifest"):
                        train_model(train, validation, manifest, checkpoint, epochs=1)
            manifest.write_text(json.dumps(original))
            validation.write_bytes(validation.read_bytes() + b"x")
            with self.assertRaisesRegex(ValueError, "checksum"):
                train_model(train, validation, manifest, checkpoint, epochs=1)
            self.assertFalse(checkpoint.exists())

    def test_rejects_manifest_fields_that_disagree_with_config(self):
        with tempfile.TemporaryDirectory() as directory:
            train, validation, manifest = fixture(Path(directory))
            original = json.loads(manifest.read_text())
            for section, key, value in (
                ("split", "seed", original["split"]["seed"] + 1),
                ("inputs", "provenance", {
                    **original["inputs"]["provenance"], "sha256": "0" * 64,
                }),
            ):
                with self.subTest(section=section, key=key):
                    changed = json.loads(json.dumps(original))
                    changed[section][key] = value
                    manifest.write_text(json.dumps(changed))
                    with self.assertRaisesRegex(ValueError, "manifest"):
                        train_model(train, validation, manifest,
                                    Path(directory) / "model.pt", epochs=1,
                                    accumulator_size=4, hidden_size=8,
                                    allow_fixture=True)


if __name__ == "__main__":
    unittest.main()
