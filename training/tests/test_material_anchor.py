import json
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import chess

try:
    import torch
except ModuleNotFoundError:
    torch = None

from training.nnue.features import board_pieces
from training.nnue.terminal_mask import load_terminal_mask, write_terminal_mask
from training.tests import test_terminal_mask

if torch is not None:
    from training.nnue import train as train_module
    from training.nnue import validate as validate_module
    from training.nnue.train import (_anchor_examples, _material_anchor_loss,
                                     material_anchor_target, stm_material_cp, train_model)


KWARGS = dict(batch_size=3, learning_rate=0.01, seed=11, accumulator_size=4,
              hidden_size=8, allow_fixture=True)


def _prepared(root):
    out, pgn = test_terminal_mask.TerminalMaskSidecarTest._fixture(None, root)
    sidecar = root / "terminal-mask.json"
    write_terminal_mask(out / "dataset.manifest.json", [pgn], sidecar)
    return out / "train.nnd", out / "validation.nnd", out / "dataset.manifest.json", sidecar


def _load(path):
    return torch.load(path, map_location="cpu", weights_only=False)


@unittest.skipUnless(torch is not None, "PyTorch is not installed")
class MaterialAnchorValueTest(unittest.TestCase):
    def test_piece_values_and_side_to_move_sign(self):
        for symbol, value in (("P", 100), ("N", 320), ("B", 330), ("R", 500), ("Q", 900)):
            board = chess.Board(f"4k3/8/8/8/8/8/8/{symbol}3K3 w - - 0 1")
            self.assertEqual(stm_material_cp(board_pieces(board), True), value, symbol)
            self.assertEqual(stm_material_cp(board_pieces(board), False), -value, symbol)
        start = chess.Board()
        self.assertEqual(stm_material_cp(board_pieces(start), True), 0)  # kings excluded
        # White up a rook for a knight, black to move: black sees -180.
        board = chess.Board("4k3/8/8/8/8/8/8/R3K1n1 b - - 0 1")
        self.assertEqual(stm_material_cp(board_pieces(board), board.turn), -180)
        self.assertAlmostEqual(material_anchor_target(-180, 800.0), math.tanh(-180 / 800))
        self.assertAlmostEqual(material_anchor_target(900, 800.0), math.tanh(1.125))

    def test_anchor_loss_averages_only_eligible_rows(self):
        predictions = torch.tensor([0.5, -0.2, 0.1], requires_grad=True)
        targets = torch.tensor([0.0, 0.3, 0.9])
        loss = _material_anchor_loss(predictions, targets, torch.tensor([True, False, True]))
        self.assertAlmostEqual(float(loss), (0.25 + 0.64) / 2, places=6)
        none = _material_anchor_loss(predictions, targets, torch.tensor([False] * 3))
        self.assertEqual(float(none), 0.0)
        none.backward()
        self.assertTrue(torch.equal(predictions.grad, torch.zeros(3)))

    def test_anchor_examples_extend_validation_examples_unchanged(self):
        with tempfile.TemporaryDirectory() as directory:
            train, _, manifest, sidecar = _prepared(Path(directory))
            plain = [example for batch in validate_module._examples(train, 4) for example in batch]
            extended = [example for batch in _anchor_examples(train, 4) for example in batch]
            mask = load_terminal_mask(sidecar, "train", train, dataset_manifest=manifest)
            self.assertEqual(len(plain), len(extended))
            for row, (base, example) in enumerate(zip(plain, extended)):
                self.assertEqual(base, example[:7])
                self.assertEqual(example[7], row)
                self.assertEqual(example[8], mask.zobrists[row])
                # Physical material uses the same side-to-move sign as the target.
                self.assertEqual(example[9] > 0, (example[6] if example[2] else -example[6]) > 0)


@unittest.skipUnless(torch is not None, "PyTorch is not installed")
class MaterialAnchorTrainingTest(unittest.TestCase):
    def test_coefficient_zero_reproduces_baseline_exactly(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train, validation, manifest, sidecar = _prepared(root)
            base = train_model(train, validation, manifest, root / "base.pt", epochs=2, **KWARGS)
            zero = train_model(train, validation, manifest, root / "zero.pt", epochs=2,
                               terminal_mask=sidecar, material_anchor_coefficient=0.0,
                               **KWARGS)
            baseline, anchored = _load(root / "base.pt"), _load(root / "zero.pt")
            self.assertNotIn("material_anchor", baseline["config"])
            for name, value in baseline["model_state_dict"].items():
                self.assertTrue(torch.equal(value, anchored["model_state_dict"][name]), name)
            self.assertEqual(base["validation"], zero["validation"])
            self.assertEqual([item["validation"] for item in base["history"]],
                             [item["validation"] for item in zero["history"]])
            recorded = anchored["config"]["material_anchor"]
            self.assertEqual(recorded["coefficient"], 0.0)
            self.assertEqual(recorded["denominator_cp"], 800.0)
            self.assertEqual(recorded["piece_values_cp"],
                             {"pawn": 100, "knight": 320, "bishop": 330, "rook": 500,
                              "queen": 900, "king": 0})
            self.assertEqual(recorded["perspective"], "side_to_move")
            mask = recorded["terminal_mask"]
            self.assertEqual(mask["eligible_records"], 1)
            self.assertEqual(mask["excluded_records"], 5)
            self.assertEqual(mask["dataset_manifest_sha256"],
                             train_module._sha256(manifest))
            self.assertEqual(mask["sidecar_sha256"], train_module._sha256(sidecar))
            self.assertIn("terminal_mask",
                          anchored["metadata"]["run_record"]["inputs"])
            objective = zero["history"][0]["training_objective"]
            self.assertEqual(objective["anchor_eligible_rows"], 1)

    def test_positive_coefficient_trains_only_on_unmasked_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train, validation, manifest, sidecar = _prepared(root)
            mask = load_terminal_mask(sidecar, "train", train, dataset_manifest=manifest)
            observed = []
            original = train_module._material_anchor_loss

            def record(predictions, targets, eligible):
                observed.extend(eligible.tolist())
                return original(predictions, targets, eligible)

            with patch.object(train_module, "_material_anchor_loss", record):
                train_model(train, validation, manifest, root / "anchor.pt", epochs=1,
                            terminal_mask=sidecar, material_anchor_coefficient=0.5, **KWARGS)
            self.assertEqual(observed, list(mask.eligible))
            train_model(train, validation, manifest, root / "base.pt", epochs=1, **KWARGS)
            anchored, baseline = _load(root / "anchor.pt"), _load(root / "base.pt")
            self.assertFalse(all(torch.equal(value, anchored["model_state_dict"][name])
                                 for name, value in baseline["model_state_dict"].items()))

    def test_masked_rows_do_not_influence_updates(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train, validation, manifest, sidecar = _prepared(root)
            mask = load_terminal_mask(sidecar, "train", train, dataset_manifest=manifest)
            original = train_module.material_anchor_target
            calls = iter(range(10 ** 6))

            def perturbed(material_cp, denominator):
                row = next(calls) % len(mask)
                return original(material_cp, denominator) + (0.0 if mask.eligible[row] else 0.7)

            kwargs = dict(epochs=1, terminal_mask=sidecar, material_anchor_coefficient=0.5,
                          **KWARGS)
            train_model(train, validation, manifest, root / "plain.pt", **kwargs)
            with patch.object(train_module, "material_anchor_target", perturbed):
                train_model(train, validation, manifest, root / "perturbed.pt", **kwargs)
            plain, changed = _load(root / "plain.pt"), _load(root / "perturbed.pt")
            for name, value in plain["model_state_dict"].items():
                self.assertTrue(torch.equal(value, changed["model_state_dict"][name]), name)

    def test_resume_matches_uninterrupted_anchor_training(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train, validation, manifest, sidecar = _prepared(root)
            kwargs = dict(terminal_mask=sidecar, material_anchor_coefficient=0.5, **KWARGS)
            train_model(train, validation, manifest, root / "full.pt", epochs=3, **kwargs)
            train_model(train, validation, manifest, root / "resumed.pt", epochs=1, **kwargs)
            train_model(train, validation, manifest, root / "resumed.pt", epochs=3,
                        resume=True, **kwargs)
            full, resumed = _load(root / "full.latest.pt"), _load(root / "resumed.latest.pt")
            for name, value in full["model_state_dict"].items():
                self.assertTrue(torch.equal(value, resumed["model_state_dict"][name]), name)
            self.assertEqual(full["history"], resumed["history"])
            self.assertEqual(resumed["metadata"]["run_record"]["resume"]["start_epoch"], 1)
            with self.assertRaisesRegex(ValueError, "configuration or dataset manifest"):
                train_model(train, validation, manifest, root / "resumed.pt", epochs=3,
                            resume=True, **{**kwargs, "material_anchor_coefficient": 0.25})
            with self.assertRaisesRegex(ValueError, "configuration or dataset manifest"):
                train_model(train, validation, manifest, root / "resumed.pt", epochs=3,
                            resume=True, **KWARGS)

    def test_invalid_anchor_settings_fail_before_checkpoint_creation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            train, validation, manifest, sidecar = _prepared(root)
            for options, message in (
                    ({"material_anchor_coefficient": 0.05}, "requires a terminal mask"),
                    ({"terminal_mask": sidecar, "material_anchor_coefficient": -1.0},
                     "non-negative"),
                    ({"terminal_mask": sidecar, "material_anchor_coefficient": 0.05,
                      "material_anchor_denominator_cp": 0.0}, "positive")):
                with self.assertRaisesRegex(ValueError, message):
                    train_model(train, validation, manifest, root / "bad.pt", epochs=1,
                                **options, **KWARGS)
            tampered = root / "tampered-mask.json"
            payload = json.loads(sidecar.read_text())
            payload["splits"]["train"]["eligible_records"] += 1
            tampered.write_text(json.dumps(payload))
            with self.assertRaisesRegex(ValueError, "eligible count mismatch"):
                train_model(train, validation, manifest, root / "bad.pt", epochs=1,
                            terminal_mask=tampered, material_anchor_coefficient=0.05, **KWARGS)
            self.assertFalse((root / "bad.pt").exists())

    def test_cli_forwards_anchor_options(self):
        captured = {}

        def fake(*args, **kwargs):
            captured.update(kwargs)
            return {}

        with patch.object(train_module, "train_model", fake), \
                patch("sys.stdout"):
            train_module.main(["t.nnd", "v.nnd", "m.json", "c.pt", "--epochs", "1",
                               "--accumulator-size", "64", "--hidden-size", "16",
                               "--terminal-mask", "mask.json",
                               "--material-anchor-coefficient", "0.05",
                               "--material-anchor-denominator-cp", "800"])
        self.assertEqual(captured["terminal_mask"], Path("mask.json"))
        self.assertEqual(captured["material_anchor_coefficient"], 0.05)
        self.assertEqual(captured["material_anchor_denominator_cp"], 800.0)


if __name__ == "__main__":
    unittest.main()
