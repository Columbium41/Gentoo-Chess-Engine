import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import chess

from training.nnue.manifest import prepare_dataset
from training.nnue.sample_positions import zobrist_key
from training.nnue.revise_labels import revise_mate_zero_labels


class ReviseLabelsTest(unittest.TestCase):
    def test_publishes_separate_hashed_mate_zero_revision_and_audit(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "old.jsonl"
            provenance = root / "old.manifest.json"
            output = root / "revised.jsonl"
            manifest = root / "revision.json"
            fen = "7k/6Q1/6K1/8/8/8/8/8 b - - 0 1"
            original = {
                "game_id": "g1", "root_game_id": "root-1",
                "zobrist": zobrist_key(chess.Board(fen)), "fen": fen,
                "ply": 0, "source": 1, "phase": "endgame", "teacher_depth": 8,
                "teacher_score": {"kind": "mate", "value": 0},
                "teacher_score_cp": 0, "target": 0.0, "target_scale": 0.01,
            }
            source.write_text(json.dumps(original, sort_keys=True) + "\n")
            contract = {
                "perspective": "side_to_move", "raw_units": "uci_centipawns",
                "target_units": "normalized_evaluator_units", "target_scale": 0.01,
                "formula": "2 / (1 + exp(-score_cp / 400)) - 1",
                "mate_score_cp": 30000, "uci_cp_conversion": "none",
            }
            provenance.write_text(json.dumps({
                "output_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                "record_count": 1, "score_contract": contract,
                "teacher": {"identity": {"name": "teacher"},
                            "effective_options": {"Hash": 16, "Threads": 1, "MultiPV": 1}},
                "label_config": {
                    "depth": 8, "hash_mb": 16, "threads": 1, "multipv": 1,
                    "cache_reset": "ucinewgame_and_isready_before_each_position",
                    "position_order": "input_jsonl_order",
                },
            }))

            report = revise_mate_zero_labels(source, provenance, output, manifest)

            revised = json.loads(output.read_text())
            payload = json.loads(manifest.read_text())
            self.assertEqual(revised["game_id"], original["game_id"])
            self.assertEqual(revised["root_game_id"], original["root_game_id"])
            self.assertEqual(revised["teacher_score_cp"], -30000)
            self.assertEqual(revised["target"], -1.0)
            self.assertEqual(report["correction_count"], 1)
            self.assertEqual(payload["source_sha256"], hashlib.sha256(source.read_bytes()).hexdigest())
            self.assertNotEqual(payload["output_sha256"], payload["source_sha256"])
            self.assertEqual(payload["audit"][0]["game_id"], "g1")
            train, validation, dataset_manifest = (
                root / "train.nnd", root / "validation.nnd", root / "dataset.json"
            )
            prepared = prepare_dataset(output, manifest, train, validation,
                                       dataset_manifest, validation_fraction=0.0)
            self.assertEqual(prepared["teacher_labels"]["verified"], 1)

    def test_leaves_genuine_cp_zero_and_already_correct_mate_zero_unchanged(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "old.jsonl"
            provenance = root / "old.manifest.json"
            output = root / "revised.jsonl"
            manifest = root / "revision.json"
            records = [
                {"game_id": "draw", "target_scale": 0.01, "target": 0.0,
                 "teacher_score_cp": 0, "teacher_score": {"kind": "cp", "value": 0}},
                {"game_id": "mate", "target_scale": 0.01, "target": -1.0,
                 "teacher_score_cp": -30000, "teacher_score": {"kind": "mate", "value": 0}},
            ]
            source.write_text("".join(json.dumps(record) + "\n" for record in records))
            provenance.write_text(json.dumps({"output_sha256": hashlib.sha256(source.read_bytes()).hexdigest()}))
            report = revise_mate_zero_labels(source, provenance, output, manifest)
            self.assertEqual(report["correction_count"], 0)
            self.assertEqual(output.read_bytes(), source.read_bytes())

    def test_does_not_turn_nonterminal_mate_zero_into_checkmate_label(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, provenance = root / "old.jsonl", root / "old.manifest.json"
            output, manifest = root / "revised.jsonl", root / "revision.json"
            record = {
                "game_id": "g1", "fen": "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
                "teacher_score": {"kind": "mate", "value": 0},
                "teacher_score_cp": 0, "target": 0.0, "target_scale": 0.01,
            }
            source.write_text(json.dumps(record) + "\n")
            provenance.write_text(json.dumps({"output_sha256": hashlib.sha256(source.read_bytes()).hexdigest()}))
            with self.assertRaisesRegex(ValueError, "not a checkmated position"):
                revise_mate_zero_labels(source, provenance, output, manifest)
            self.assertFalse(output.exists())
            self.assertFalse(manifest.exists())


if __name__ == "__main__":
    unittest.main()
