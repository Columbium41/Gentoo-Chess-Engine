import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import chess

from training.nnue.dataset import read_dataset
from training.nnue.sample_positions import zobrist_key
from training.nnue.manifest import main, prepare_dataset


TARGET_SCALE = 0.01
START_FEN = chess.Board().fen(en_passant="fen")
CONTRACT = {
    "perspective": "side_to_move",
    "raw_units": "uci_centipawns",
    "target_units": "normalized_evaluator_units",
    "target_scale": TARGET_SCALE,
    "formula": "2 / (1 + exp(-score_cp / 400)) - 1",
    "mate_score_cp": 30000,
    "uci_cp_conversion": "none",
}


def make_record(game_id, fen, ply, target, source=1, phase="opening"):
    board = chess.Board(fen)
    return {
        "game_id": game_id,
        "fen": fen,
        "ply": ply,
        "zobrist": zobrist_key(board),
        "source": source,
        "phase": phase,
        "target": target,
        "target_scale": TARGET_SCALE,
    }


def write_jsonl(path, records):
    payload = "".join(
        json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n"
        for record in records
    ).encode("utf-8")
    path.write_bytes(payload)
    return hashlib.sha256(payload).hexdigest()


def write_provenance(path, *, input_sha256, record_count, contract=CONTRACT):
    path.write_text(
        json.dumps(
            {
                "manifest_version": 1,
                "output_path": "labels.jsonl",
                "output_sha256": input_sha256,
                "record_count": record_count,
                "teacher": {
                    "path": "/engines/teacher",
                    "sha256": "teacher-hash",
                    "identity": {"name": "teacher", "author": "test"},
                    "score_contract": contract,
                },
                "score_contract": contract,
            },
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )


def fixture_records():
    board = chess.Board()
    first = board.fen(en_passant="fen")
    board.push_uci("e2e4")
    second = board.fen(en_passant="fen")
    board.push_uci("e7e5")
    third = board.fen(en_passant="fen")
    return [
        make_record("game-a", first, 0, 0.10),
        make_record("game-a", second, 1, 0.20),
        make_record("game-b", third, 2, -0.10, source=2, phase="middlegame"),
    ]


class ManifestTest(unittest.TestCase):
    def make_fixture(self, root):
        labels = root / "labels.jsonl"
        records = fixture_records()
        digest = write_jsonl(labels, records)
        provenance = root / "labels.manifest.json"
        write_provenance(
            provenance,
            input_sha256=digest,
            record_count=len(records),
        )
        return labels, provenance, records

    def test_prepare_dataset_writes_provenance_backed_train_and_validation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            labels, provenance, records = self.make_fixture(root)
            train = root / "train.nnd"
            validation = root / "validation.nnd"
            manifest = root / "dataset.manifest.json"

            payload = prepare_dataset(
                labels,
                provenance,
                train,
                validation,
                manifest,
                validation_fraction=0.5,
                seed=7,
            )

            self.assertEqual(payload["record_count"], len(records))
            self.assertEqual(payload["feature_layout_id"], 1)
            self.assertEqual(payload["score_contract"], CONTRACT)
            self.assertEqual(payload["teacher"]["identity"]["name"], "teacher")
            self.assertEqual(payload["split"]["group_count"], 2)
            self.assertEqual(payload["split"]["validation_group_count"], 1)
            self.assertGreater(payload["records"]["train"], 0)
            self.assertGreater(payload["records"]["validation"], 0)
            self.assertEqual(
                payload["records"]["train"] + payload["records"]["validation"],
                len(records),
            )
            self.assertEqual(
                payload["outputs"]["train"]["sha256"],
                hashlib.sha256(train.read_bytes()).hexdigest(),
            )
            self.assertEqual(
                payload["outputs"]["validation"]["sha256"],
                hashlib.sha256(validation.read_bytes()).hexdigest(),
            )
            decoded = list(read_dataset(train)) + list(read_dataset(validation))
            self.assertTrue(all(len(record.board) == 64 for record in decoded))
            self.assertTrue(
                any(record.board[4] == 6 and record.board[60] == 12
                    for record in decoded)
            )
            self.assertEqual(
                len(decoded),
                len(records),
            )
            saved = json.loads(manifest.read_text(encoding="utf-8"))
            self.assertEqual(saved["config_sha256"], payload["config_sha256"])

    def test_same_seed_produces_identical_dataset_bytes_and_split_hashes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            labels, provenance, _ = self.make_fixture(root)
            first_root = root / "first"
            second_root = root / "second"
            first_root.mkdir()
            second_root.mkdir()

            first = prepare_dataset(
                labels,
                provenance,
                first_root / "train.nnd",
                first_root / "validation.nnd",
                first_root / "manifest.json",
                validation_fraction=0.5,
                seed=19,
            )
            second = prepare_dataset(
                labels,
                provenance,
                second_root / "train.nnd",
                second_root / "validation.nnd",
                second_root / "manifest.json",
                validation_fraction=0.5,
                seed=19,
            )

            self.assertEqual(
                (first_root / "train.nnd").read_bytes(),
                (second_root / "train.nnd").read_bytes(),
            )
            self.assertEqual(
                (first_root / "validation.nnd").read_bytes(),
                (second_root / "validation.nnd").read_bytes(),
            )
            self.assertEqual(first["split"], second["split"])
            self.assertNotEqual(
                first["split"]["train_game_ids_sha256"],
                first["split"]["validation_game_ids_sha256"],
            )

    def test_command_line_handoff_publishes_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            labels, provenance, _ = self.make_fixture(root)
            self.assertEqual(
                main(
                    [
                        str(labels),
                        str(provenance),
                        str(root / "train.nnd"),
                        str(root / "validation.nnd"),
                        str(root / "dataset.manifest.json"),
                        "--validation-fraction",
                        "0.5",
                        "--seed",
                        "7",
                    ]
                ),
                0,
            )
            self.assertTrue((root / "dataset.manifest.json").is_file())

    def test_rejects_bad_provenance_and_leaves_existing_outputs_unchanged(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            labels, provenance, _ = self.make_fixture(root)
            train = root / "train.nnd"
            validation = root / "validation.nnd"
            manifest = root / "dataset.manifest.json"
            for path in (train, validation, manifest):
                path.write_text("sentinel\n", encoding="utf-8")

            bad = json.loads(provenance.read_text(encoding="utf-8"))
            bad["output_sha256"] = "wrong"
            provenance.write_text(json.dumps(bad), encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "checksum"):
                prepare_dataset(
                    labels,
                    provenance,
                    train,
                    validation,
                    manifest,
                )

            self.assertEqual(train.read_text(encoding="utf-8"), "sentinel\n")
            self.assertEqual(
                validation.read_text(encoding="utf-8"), "sentinel\n"
            )
            self.assertEqual(manifest.read_text(encoding="utf-8"), "sentinel\n")

    def test_rejects_invalid_record_contracts(self):
        cases = (
            ("missing game_id", lambda record: record.pop("game_id"), "game_id"),
            ("missing target scale", lambda record: record.pop("target_scale"), "target_scale"),
            ("wrong target scale", lambda record: record.update(target_scale=1.0), "target scale"),
            ("invalid FEN", lambda record: record.update(fen="not a fen"), "FEN"),
            ("wrong Zobrist", lambda record: record.update(zobrist=0), "Zobrist"),
        )
        for name, mutate, message in cases:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                records = fixture_records()
                mutate(records[0])
                labels = root / "labels.jsonl"
                digest = write_jsonl(labels, records)
                provenance = root / "labels.manifest.json"
                write_provenance(
                    provenance,
                    input_sha256=digest,
                    record_count=len(records),
                )
                with self.assertRaisesRegex(ValueError, message):
                    prepare_dataset(
                        labels,
                        provenance,
                        root / "train.nnd",
                        root / "validation.nnd",
                        root / "dataset.manifest.json",
                    )

    def test_rejects_single_game_validation_split(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            labels = root / "labels.jsonl"
            records = [make_record("only-game", START_FEN, 0, 0.1)]
            digest = write_jsonl(labels, records)
            provenance = root / "labels.manifest.json"
            write_provenance(provenance, input_sha256=digest, record_count=1)

            with self.assertRaisesRegex(ValueError, "two game"):
                prepare_dataset(
                    labels,
                    provenance,
                    root / "train.nnd",
                    root / "validation.nnd",
                    root / "dataset.manifest.json",
                    validation_fraction=0.2,
                )

    def test_rejects_missing_teacher_contract_and_record_count(self):
        cases = (
            ("teacher", lambda value: value.pop("teacher"), "teacher metadata"),
            (
                "contract",
                lambda value: (value.pop("score_contract"),
                               value["teacher"].pop("score_contract")),
                "score contract",
            ),
            ("count", lambda value: value.update(record_count=99), "record count"),
        )
        for name, mutate, message in cases:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                labels, provenance, records = self.make_fixture(root)
                value = json.loads(provenance.read_text(encoding="utf-8"))
                mutate(value)
                provenance.write_text(json.dumps(value), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, message):
                    prepare_dataset(
                        labels,
                        provenance,
                        root / "train.nnd",
                        root / "validation.nnd",
                        root / "dataset.manifest.json",
                    )


if __name__ == "__main__":
    unittest.main()
