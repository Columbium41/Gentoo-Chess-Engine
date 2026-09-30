import hashlib
import json
import math
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import chess
import torch

from training.nnue.audit import _capture_pairs, _color_mirror, _parser as audit_parser, audit_checkpoint
from training.nnue.dataset import PositionRecord, read_dataset, write_dataset
from training.nnue.features import feature_indices
from training.nnue.manifest import verify_split_membership
from training.nnue.prepare_experiment import (
    compare_label_revision, prepare_balanced_dataset, prepare_fixed_split, quota_mix_records,
)
from training.nnue.sample_positions import zobrist_key
from training.nnue.spec import FEATURE_COUNT
from training.nnue.model import NnueModel
import training.artifacts as artifacts


CONTRACT = {"perspective": "side_to_move", "target_units": "normalized_evaluator_units",
            "target_scale": 0.01}


def labels_fixture(root):
    rows = []
    starts = ("e2e4 e7e5 g1f3", "d2d4 d7d5 c2c4", "c2c4 e7e6 d2d4", "g1f3 d7d5 e2e4")
    for game, moves in enumerate(starts):
        board = chess.Board()
        for ply, move in enumerate(moves.split()):
            board.push_uci(move)
            rows.append((f"game-{game}", f"root-{game//2}", board.copy(), ply))
    path = root / "labels.jsonl"
    records = []
    for game, lineage, board, ply in rows:
        records.append({"game_id": game, "root_game_id": lineage,
                        "fen": board.fen(en_passant="fen"), "zobrist": zobrist_key(board),
                        "ply": ply, "source": 1, "phase": "opening",
                        "target": 0.2 if int(game[-1]) < 2 else -0.2,
                        "target_scale": .01})
    path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in records))
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    provenance = root / "labels.manifest.json"
    provenance.write_text(json.dumps({"output_sha256": digest, "record_count": len(records),
                                      "teacher": {"identity": {"name": "legacy"}, "score_contract": CONTRACT},
                                      "score_contract": CONTRACT}))
    return path, provenance, records


def nnd_records(records):
    result = []
    for row in records:
        board = chess.Board(row["fen"])
        squares = bytearray(64)
        for square, piece in board.piece_map().items():
            squares[square] = piece.piece_type + (0 if piece.color else 6)
        rights = (int(board.has_kingside_castling_rights(chess.WHITE))
                  | int(board.has_queenside_castling_rights(chess.WHITE)) << 1
                  | int(board.has_kingside_castling_rights(chess.BLACK)) << 2
                  | int(board.has_queenside_castling_rights(chess.BLACK)) << 3)
        result.append(PositionRecord(row["zobrist"], bytes(squares), int(board.turn), rights,
                                     -1 if board.ep_square is None else board.ep_square,
                                     row["ply"], row["target"], row["source"]))
    return result


class ExperimentToolsTest(unittest.TestCase):
    def test_capture_diagnostics_align_odd_even_paths_and_separate_quiet_paths(self):
        parent = chess.Board(); parent.push_uci("e2e4"); parent.push_uci("d7d5")
        cases = []
        for moves in (("e4d5",), ("e4e5",), ("e4e5", "c7c5")):
            board = parent.copy()
            for uci in moves:
                board.push_uci(uci)
            row = {"parent_fen": parent.fen(en_passant="fen"),
                   "parent_zobrist": zobrist_key(parent),
                   "moves": list(moves), "fen": board.fen(en_passant="fen"),
                   "zobrist": zobrist_key(board), "target": .4,
                   "teacher_score": {"kind": "cp", "value": -100}, "teacher_score_cp": -100}
            cases.append(row)

        class SideToMoveModel:
            def __call__(self, white, black, turn):
                return torch.tensor([.2 if turn else -.2])

        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "paths.jsonl"
            source.write_text("".join(json.dumps(row) + "\n" for row in cases))
            report = _capture_pairs(SideToMoveModel(), source, limit=10)
            groups = report["categories"]
            self.assertEqual(groups["capture"]["count"], 1)
            self.assertEqual(groups["quiet_move"]["count"], 1)
            self.assertEqual(groups["quiet_continuation"]["count"], 1)
            capture = groups["capture"]["paths"][0]
            self.assertEqual(capture["static_delta_parent_pov"], 0.0)
            self.assertEqual(capture["material_delta_parent_pov"], 1)
            self.assertEqual(capture["teacher_response_parent_pov_cp"], 100)
            self.assertEqual(capture["teacher_target_parent_pov"], -.4)
            identities = [path["path_sha256"] for group in groups.values() for path in group["paths"]]
            source.write_text("".join(json.dumps(row) + "\n" for row in reversed(cases)))
            repeated = _capture_pairs(SideToMoveModel(), source, limit=10)
            repeated_ids = [path["path_sha256"] for group in repeated["categories"].values()
                            for path in group["paths"]]
            self.assertCountEqual(identities, repeated_ids)

    def test_capture_replay_rejects_illegal_uci_path(self):
        board = chess.Board()
        row = {"parent_fen": board.fen(), "parent_zobrist": zobrist_key(board),
               "moves": ["e2e5"], "fen": board.fen(), "zobrist": zobrist_key(board)}

        class Model:
            pass

        with tempfile.TemporaryDirectory() as temporary:
            source = Path(temporary) / "illegal.jsonl"
            source.write_text(json.dumps(row) + "\n")
            with self.assertRaisesRegex(ValueError, "illegal parent-child continuation"):
                _capture_pairs(Model(), source)

    def test_fixed_roles_and_revision_keep_membership_and_holdout_bytes(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            labels, provenance, rows = labels_fixture(root)
            # Fixed two-root split; each root has two games and three records.
            train = root / "reference-train.nnd"
            valid = root / "reference-validation.nnd"
            write_dataset(train, nnd_records(rows[:6]))
            write_dataset(valid, nnd_records(rows[6:]))
            original_validation = valid.read_bytes()
            out = root / "revision"
            result = prepare_fixed_split(labels, provenance, train, valid,
                                         out / "train.nnd", out / "validation.nnd", out / "manifest.json")
            self.assertEqual(valid.read_bytes(), original_validation)
            self.assertEqual(result["records"]["train"], 6)
            proof = verify_split_membership(out / "train.nnd", out / "validation.nnd", out / "manifest.json")
            self.assertEqual(proof["train_root_games"], 1)
            self.assertEqual(proof["validation_root_games"], 1)

            corrected = root / "corrected.jsonl"
            changed_rows = [dict(row) for row in rows]
            for row in changed_rows[-2:]:
                row["target"] = 0.0
            corrected.write_text("".join(json.dumps(row) + "\n" for row in changed_rows))
            delta = compare_label_revision(labels, corrected, train, valid)
            self.assertEqual(delta["validation"]["changed_targets"], 2)

    def test_fixed_roles_reject_root_game_leak_even_when_keys_are_covered(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            labels, provenance, rows = labels_fixture(root)
            train, valid = root / "train.nnd", root / "valid.nnd"
            # A root-game's first game is in train and its second game in validation.
            write_dataset(train, nnd_records(rows[:3] + rows[6:9]))
            write_dataset(valid, nnd_records(rows[3:6] + rows[9:]))
            with self.assertRaisesRegex(ValueError, "leaks root game"):
                prepare_fixed_split(labels, provenance, train, valid,
                                    root / "out-train.nnd", root / "out-valid.nnd", root / "out.json")

    def test_output_aliases_and_late_publish_failure_leave_no_partial_set(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            labels, provenance, rows = labels_fixture(root)
            train, valid = root / "train.nnd", root / "valid.nnd"
            write_dataset(train, nnd_records(rows[:6]))
            write_dataset(valid, nnd_records(rows[6:]))
            alias = root / "alias.nnd"
            alias.symlink_to(root / "out-train.nnd")
            with self.assertRaisesRegex(ValueError, "collide"):
                prepare_fixed_split(labels, provenance, train, valid, root / "out-train.nnd", alias,
                                    root / "out.json")
            self.assertFalse((root / "out-train.nnd").exists())

            original_replace = artifacts.os.replace
            calls = 0
            def fail_on_fourth(source, destination):
                nonlocal calls
                calls += 1
                if calls == 4:
                    raise OSError("injected late publication failure")
                return original_replace(source, destination)
            with patch.object(artifacts.os, "replace", side_effect=fail_on_fourth):
                with self.assertRaisesRegex(OSError, "injected"):
                    prepare_fixed_split(labels, provenance, train, valid,
                                        root / "failed-train.nnd", root / "failed-valid.nnd",
                                        root / "failed.json")
            self.assertFalse(any((root / name).exists() for name in
                                 ("failed-train.nnd", "failed-valid.nnd", "failed.json",
                                  "failed.manifest.membership.json")))

    def test_balanced_publication_keeps_original_validation_and_strict_proof(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            labels, provenance, rows = labels_fixture(root)
            train, valid = root / "train.nnd", root / "valid.nnd"
            write_dataset(train, nnd_records(rows[:6]))
            write_dataset(valid, nnd_records(rows[6:]))
            original_validation = valid.read_bytes()
            output = root / "balanced"
            result = prepare_balanced_dataset(labels, provenance, train, valid, output, cap=1)
            self.assertEqual((output / "validation.nnd").read_bytes(), original_validation)
            self.assertEqual(result["records"]["validation"], 6)
            proof = verify_split_membership(output / "train.nnd", output / "validation.nnd",
                                            output / "dataset.manifest.json")
            self.assertEqual(proof["train_records"], result["records"]["train"])
            self.assertTrue((output / "quota.json").is_file())

    def test_quota_keeps_all_sparse_buckets_and_caps_only_dominant_buckets(self):
        with tempfile.TemporaryDirectory() as temp:
            board = chess.Board()
            encoded = bytearray(64)
            for square, piece in board.piece_map().items():
                encoded[square] = piece.piece_type + (0 if piece.color else 6)
            key = zobrist_key(board)
            sparse = [PositionRecord(key+i, bytes(encoded), 1, 0, -1, 0, -0.5, 1) for i in range(2)]
            dominant = [PositionRecord(key+100+i, bytes(encoded), 1, 0, -1, 0, .5, 1) for i in range(10)]
            selected, report = quota_mix_records(sparse + dominant, cap=3, seed=9)
            self.assertEqual(len(selected), 5)
            self.assertEqual(report["after"]["equal|negative"], 2)
            self.assertEqual(report["after"]["equal|positive"], 3)

    def test_toy_audit_reports_coverage_clipping_gradients_and_mirror(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            board = chess.Board()
            records = []
            for move in ("e2e4", "d2d4", "c2c4", "g1f3"):
                board = chess.Board(); board.push_uci(move)
                squares = bytearray(64)
                for square, piece in board.piece_map().items():
                    squares[square] = piece.piece_type + (0 if piece.color else 6)
                rights = (int(board.has_kingside_castling_rights(chess.WHITE))
                          | int(board.has_queenside_castling_rights(chess.WHITE)) << 1
                          | int(board.has_kingside_castling_rights(chess.BLACK)) << 2
                          | int(board.has_queenside_castling_rights(chess.BLACK)) << 3)
                records.append(PositionRecord(zobrist_key(board), bytes(squares), int(board.turn),
                                              rights, -1 if board.ep_square is None else board.ep_square,
                                              1, .2, 1))
            train = root / "train.nnd"; valid = root / "valid.nnd"
            write_dataset(train, records[:3]); write_dataset(valid, records[3:])
            model = NnueModel(FEATURE_COUNT, 4, 4)
            config = {"feature_count": FEATURE_COUNT, "accumulator_size": 4, "hidden_size": 4,
                      "batch_size": 2}
            checkpoint = root / "model.pt"
            torch.save({"model_state_dict": model.state_dict(), "metadata": {"config": config}}, checkpoint)
            report = audit_checkpoint(checkpoint, {"master": valid}, train, probe_size=2)
            self.assertEqual(report["validation"]["master"]["metrics"]["metric_version"], 2)
            self.assertIn("unseen_holdout_features", report["validation"]["master"]["features"])
            probe = report["training_probe"]["selected_checkpoint"]
            self.assertTrue(probe["gradients"])
            self.assertTrue(all(0 <= layer["at_or_below_zero"] <= 1
                                for layer in probe["clipping"].values()))
            self.assertEqual(report["training_probe"]["probe_ids"],
                             report["identities"]["probe_zobrist_ids"])
            self.assertIn("seeded_initial_model", report["training_probe"])
            self.assertIn("master", report["color_mirror"])
            mirrored = board.mirror()
            with torch.no_grad():
                original_value = float(model(*([feature_indices(board)[i] for i in (0, 1)]), board.turn).item())
                mirrored_features = feature_indices(mirrored)
                mirrored_value = float(model([mirrored_features[0]], [mirrored_features[1]], mirrored.turn).item())
            expected = abs(original_value - mirrored_value)
            self.assertNotEqual(records[-1].target, 0.0)
            observed = _color_mirror(model, {"asymmetric": valid}, limit=1)["asymmetric"]
            self.assertAlmostEqual(observed["mean_abs_delta"], expected)
            self.assertEqual(observed["target_mapping"],
                             "unchanged side-to-move normalized target under color swap and rank mirror")

    def test_audit_cli_accepts_named_validation_dataset(self):
        args = audit_parser().parse_args(["model.pt", "train.nnd", "--validation",
                                          "challenge=challenge.nnd", "--output", "audit.json"])
        self.assertEqual(args.validation, ["challenge=challenge.nnd"])


if __name__ == "__main__":
    unittest.main()
