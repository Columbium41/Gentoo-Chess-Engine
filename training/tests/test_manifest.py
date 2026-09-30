import hashlib
import json
import math
import tempfile
import unittest
from pathlib import Path

import chess

from training.nnue.dataset import read_dataset, write_dataset
from training.nnue.sample_positions import zobrist_key
from training.nnue.manifest import main, prepare_dataset, verify_split_membership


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
        make_record("game-b", third, 2, -0.10, source=2, phase="opening"),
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

    def write_verified_source(self, root, *, score=400, target=None, depth=8,
                              score_kind="cp", score_value=400):
        record = fixture_records()[0]
        record.update({
            "teacher_score_cp": score,
            "target": target if target is not None else math.tanh(score / 800),
            "teacher_depth": depth,
            "teacher_score": {"kind": score_kind, "value": score_value},
        })
        labels = root / "verified.jsonl"
        digest = write_jsonl(labels, [record])
        provenance = root / "verified.manifest.json"
        write_provenance(provenance, input_sha256=digest, record_count=1)
        value = json.loads(provenance.read_text())
        value["label_config"] = {
            "depth": 8, "hash_mb": 16, "threads": 1, "multipv": 1,
            "cache_reset": "ucinewgame_and_isready_before_each_position",
            "position_order": "input_jsonl_order",
        }
        value["parser"] = {
            "version": 2, "teacher_source_sha256": "a" * 64,
            "labeler_source_sha256": "b" * 64,
        }
        value["label_transform"] = {
            "name": "tanh_score_over_two_temperature", "temperature_cp": 400.0,
            "target_scale": TARGET_SCALE, "mate_score_cp": 30000,
        }
        value["teacher"]["effective_options"] = {
            "Hash": 16, "Threads": 1, "MultiPV": 1,
        }
        provenance.write_text(json.dumps(value))
        return labels, provenance, record

    def make_opening_cluster_fixture(self, root):
        board = chess.Board()
        moves = ((), ("e2e4",), ("e2e4", "e7e5"), ("d2d4",), ("g1f3",))
        records = []
        for index, line in enumerate(moves):
            position = chess.Board()
            for move in line:
                position.push_uci(move)
            root_id = f"root-{index}"
            row = make_record(f"game-{index}", position.fen(en_passant="fen"), len(line), .1)
            row["root_game_id"] = root_id
            row["opening_cluster_id"] = "shared-opening" if index in (0, 1) else f"cluster-{index}"
            records.append(row)
        labels = root / "clustered.jsonl"
        digest = write_jsonl(labels, records)
        provenance = root / "clustered.manifest.json"
        write_provenance(provenance, input_sha256=digest, record_count=len(records))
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
            self.assertEqual(payload["teacher_labels"]["legacy_unverified"], len(records))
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
            proof = verify_split_membership(train, validation, manifest)
            self.assertEqual(proof["train_records"] + proof["validation_records"], len(records))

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
            ("wrong phase", lambda record: record.update(phase="middlegame"), "phase must be opening"),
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

    def test_rejects_teacher_target_sign_and_depth_contradictions(self):
        cases = (
            ("opposite sign", {"score": 400, "target": -0.005}, "target sign"),
            ("short search", {"score": 400, "depth": 7}, "teacher depth"),
        )
        for name, fields, message in cases:
            with self.subTest(name=name), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                labels, provenance, _ = self.write_verified_source(root, **fields)
                with self.assertRaisesRegex(ValueError, message):
                    prepare_dataset(labels, provenance, root / "t.nnd", root / "v.nnd",
                                    root / "manifest.json", validation_fraction=0.0)

    def test_stale_mate_zero_is_explicitly_classified_as_legacy_noise(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            labels, provenance, record = self.write_verified_source(
                root, score=0, target=0.0, score_kind="mate", score_value=0,
            )
            record["teacher_score_cp"] = 0
            labels.write_text(json.dumps(record) + "\n")
            value = json.loads(provenance.read_text())
            value["output_sha256"] = hashlib.sha256(labels.read_bytes()).hexdigest()
            provenance.write_text(json.dumps(value))
            payload = prepare_dataset(labels, provenance, root / "t.nnd", root / "v.nnd",
                                      root / "manifest.json", validation_fraction=0.0)
            self.assertEqual(payload["teacher_labels"]["verified"], 0)
            self.assertEqual(payload["teacher_labels"]["legacy_unverified"], 1)

    def test_rejects_corrected_mate_zero_claim_on_nonterminal_board(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            labels, provenance, record = self.write_verified_source(
                root, score=-30000, target=-1.0, score_kind="mate", score_value=0,
            )
            record["teacher_score_cp"] = -30000
            labels.write_text(json.dumps(record) + "\n")
            value = json.loads(provenance.read_text())
            value["output_sha256"] = hashlib.sha256(labels.read_bytes()).hexdigest()
            provenance.write_text(json.dumps(value))
            with self.assertRaisesRegex(ValueError, "requires a checkmated position"):
                prepare_dataset(labels, provenance, root / "t.nnd", root / "v.nnd",
                                root / "manifest.json", validation_fraction=0.0)

    def test_split_verifier_rejects_forged_membership_sidecar(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            labels, provenance, _ = self.make_fixture(root)
            train, validation, manifest = (root / name for name in
                                           ("train.nnd", "validation.nnd", "manifest.json"))
            prepare_dataset(labels, provenance, train, validation, manifest,
                            validation_fraction=0.5, seed=7)
            payload = json.loads(manifest.read_text())
            sidecar_path = Path(payload["split_membership"]["path"])
            sidecar = json.loads(sidecar_path.read_text())
            sidecar["train"][0]["game_id"] = "forged-game"
            sidecar_path.write_text(json.dumps(sidecar, sort_keys=True, separators=(",", ":")) + "\n")
            payload["split_membership"]["sha256"] = hashlib.sha256(sidecar_path.read_bytes()).hexdigest()
            manifest.write_text(json.dumps(payload))
            with self.assertRaisesRegex(ValueError, "contradicts source"):
                verify_split_membership(train, validation, manifest)

    def test_split_verifier_rejects_swapped_sidecar_split_assignments(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            labels, provenance, _ = self.make_fixture(root)
            train, validation, manifest = (root / name for name in
                                           ("train.nnd", "validation.nnd", "manifest.json"))
            prepare_dataset(labels, provenance, train, validation, manifest,
                            validation_fraction=0.5, seed=7)
            payload = json.loads(manifest.read_text())
            sidecar_path = Path(payload["split_membership"]["path"])
            sidecar = json.loads(sidecar_path.read_text())
            sidecar["train"], sidecar["validation"] = sidecar["validation"], sidecar["train"]
            sidecar_path.write_text(json.dumps(sidecar, sort_keys=True, separators=(",", ":")) + "\n")
            payload["split_membership"]["sha256"] = hashlib.sha256(sidecar_path.read_bytes()).hexdigest()
            manifest.write_text(json.dumps(payload))
            with self.assertRaisesRegex(ValueError, "do not match split membership proof"):
                verify_split_membership(train, validation, manifest)

    def test_split_verifier_checks_recorded_nnd_output_hashes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            labels, provenance, _ = self.make_fixture(root)
            train, validation, manifest = (root / name for name in
                                           ("train.nnd", "validation.nnd", "manifest.json"))
            prepare_dataset(labels, provenance, train, validation, manifest,
                            validation_fraction=0.5, seed=7)
            payload = json.loads(manifest.read_text())
            payload["outputs"]["train"]["sha256"] = "0" * 64
            manifest.write_text(json.dumps(payload))
            with self.assertRaisesRegex(ValueError, "train NND checksum"):
                verify_split_membership(train, validation, manifest)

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

    def test_root_game_descendants_stay_in_one_split(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            board = chess.Board()
            second = board.copy()
            second.push_uci("e2e4")
            third = second.copy()
            third.push_uci("e7e5")
            records = [
                make_record("root-a", board.fen(en_passant="fen"), 0, 0.1),
                make_record("continuation-a", second.fen(en_passant="fen"), 1, 0.1),
                make_record("root-b", third.fen(en_passant="fen"), 2, -0.1),
            ]
            records[1]["root_game_id"] = "root-a"
            records[2]["root_game_id"] = "root-b"
            labels = root / "labels.jsonl"
            digest = write_jsonl(labels, records)
            provenance = root / "labels.manifest.json"
            write_provenance(provenance, input_sha256=digest, record_count=len(records))
            train, validation, manifest = (root / name for name in
                                           ("train.nnd", "validation.nnd", "dataset.json"))
            prepare_dataset(labels, provenance, train, validation, manifest,
                            validation_fraction=0.5, seed=3)
            proof = verify_split_membership(train, validation, manifest)
            self.assertEqual(proof["train_root_games"] + proof["validation_root_games"], 2)
            payload = json.loads(manifest.read_text())
            sidecar = json.loads(Path(payload["split_membership"]["path"]).read_text())
            train_roots = {item["root_game_id"] for item in sidecar["train"]}
            validation_roots = {item["root_game_id"] for item in sidecar["validation"]}
            self.assertFalse(train_roots & validation_roots)

    def test_shared_opening_cluster_joins_roots_but_independent_clusters_can_split(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            labels, provenance, records = self.make_opening_cluster_fixture(root)
            train, validation, manifest = (root / name for name in
                                           ("train.nnd", "validation.nnd", "dataset.json"))
            prepare_dataset(labels, provenance, train, validation, manifest,
                            validation_fraction=.5, seed=11)
            proof = verify_split_membership(train, validation, manifest)
            self.assertEqual(proof["train_root_games"] + proof["validation_root_games"], 5)
            self.assertGreater(proof["train_opening_clusters"], 0)
            self.assertGreater(proof["validation_opening_clusters"], 0)
            payload = json.loads(manifest.read_text())
            sidecar = json.loads(Path(payload["split_membership"]["path"]).read_text())
            train_rows, validation_rows = sidecar["train"], sidecar["validation"]
            train_roots = {row["root_game_id"] for row in train_rows}
            validation_roots = {row["root_game_id"] for row in validation_rows}
            self.assertIn("root-0", train_roots | validation_roots)
            self.assertIn("root-1", train_roots | validation_roots)
            self.assertEqual("root-0" in train_roots, "root-1" in train_roots)
            self.assertEqual("root-0" in validation_roots, "root-1" in validation_roots)
            train_clusters = {row["opening_cluster_id"] for row in train_rows}
            validation_clusters = {row["opening_cluster_id"] for row in validation_rows}
            self.assertFalse(train_clusters & validation_clusters)
            self.assertNotEqual(train_clusters, validation_clusters)
            self.assertEqual({row["root_game_id"] for row in records},
                             train_roots | validation_roots)

    def test_verifier_rejects_hash_consistent_split_leaking_a_shared_cluster(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            labels, provenance, source_rows = self.make_opening_cluster_fixture(root)
            train, validation, manifest = (root / name for name in
                                           ("train.nnd", "validation.nnd", "dataset.json"))
            prepare_dataset(labels, provenance, train, validation, manifest,
                            validation_fraction=.5, seed=11)
            source_by_key = {row["zobrist"]: row for row in source_rows}
            all_records = list(read_dataset(train)) + list(read_dataset(validation))
            # Put the two different roots from the same opening cluster on opposite sides.
            train_roots = {"root-0", "root-2", "root-3"}
            rewritten_train = [record for record in all_records
                               if source_by_key[record.zobrist]["root_game_id"] in train_roots]
            rewritten_validation = [record for record in all_records
                                    if source_by_key[record.zobrist]["root_game_id"] not in train_roots]
            write_dataset(train, rewritten_train)
            write_dataset(validation, rewritten_validation)
            payload = json.loads(manifest.read_text())
            sidecar_path = Path(payload["split_membership"]["path"])
            sidecar = {"version": 1, "source_jsonl_sha256": hashlib.sha256(labels.read_bytes()).hexdigest(),
                       "train": [], "validation": []}
            for role, selected in (("train", rewritten_train), ("validation", rewritten_validation)):
                sidecar[role] = [
                    {"zobrist": record.zobrist, "game_id": source_by_key[record.zobrist]["game_id"],
                     "root_game_id": source_by_key[record.zobrist]["root_game_id"],
                     "opening_cluster_id": source_by_key[record.zobrist]["opening_cluster_id"]}
                    for record in sorted(selected, key=lambda item: item.zobrist)
                ]
            sidecar_bytes = (json.dumps(sidecar, sort_keys=True, separators=(",", ":")) + "\n").encode()
            sidecar_path.write_bytes(sidecar_bytes)
            payload["split_membership"]["sha256"] = hashlib.sha256(sidecar_bytes).hexdigest()
            payload["outputs"]["train"]["sha256"] = hashlib.sha256(train.read_bytes()).hexdigest()
            payload["outputs"]["validation"]["sha256"] = hashlib.sha256(validation.read_bytes()).hexdigest()
            manifest.write_text(json.dumps(payload))
            with self.assertRaisesRegex(ValueError, "opening-cluster membership overlaps"):
                verify_split_membership(train, validation, manifest)

    def test_sources_without_opening_clusters_keep_legacy_root_split_policy(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            labels, provenance, _ = self.make_fixture(root)
            train, validation, manifest = (root / name for name in
                                           ("train.nnd", "validation.nnd", "dataset.json"))
            seed, fraction = 19, .5
            payload = prepare_dataset(labels, provenance, train, validation, manifest,
                                      validation_fraction=fraction, seed=seed)
            expected_roots = ["game-a", "game-b"]
            import random
            random.Random(seed).shuffle(expected_roots)
            expected_validation = set(expected_roots[:1])
            saved = json.loads(manifest.read_text())
            self.assertNotIn("opening_cluster_key", saved["config"])
            self.assertNotIn("opening_cluster_count", saved["split"])
            proof = json.loads(Path(saved["split_membership"]["path"]).read_text())
            self.assertTrue(all("opening_cluster_id" not in row
                                for row in proof["train"] + proof["validation"]))
            observed_validation = {row["root_game_id"] for row in proof["validation"]}
            self.assertEqual(observed_validation, expected_validation)

    def test_repeated_selfplay_base_clusters_remain_grouped_by_dataset_splitter(self):
        from training.selfplay import _opening_schedule

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            schedule = _opening_schedule(20, seed=29)
            records = []
            for index, opening in enumerate(schedule):
                board = chess.Board()
                for uci in opening["moves"]:
                    move = chess.Move.from_uci(uci)
                    self.assertIn(move, board.legal_moves)
                    board.push(move)
                row = make_record(f"schedule-game-{index}", board.fen(en_passant="fen"),
                                  len(opening["moves"]), .1)
                row["root_game_id"] = f"schedule-root-{index}"
                row["opening_cluster_id"] = opening["opening_cluster_id"]
                records.append(row)
            self.assertEqual(len({row["zobrist"] for row in records}), len(records))
            labels = root / "selfplay.jsonl"
            digest = write_jsonl(labels, records)
            provenance = root / "selfplay.manifest.json"
            write_provenance(provenance, input_sha256=digest, record_count=len(records))
            train, validation, manifest = (root / name for name in
                                           ("train.nnd", "validation.nnd", "dataset.json"))
            prepare_dataset(labels, provenance, train, validation, manifest,
                            validation_fraction=.25, seed=17)
            proof_sidecar = json.loads(Path(json.loads(manifest.read_text())[
                "split_membership"]["path"]).read_text())
            role_by_game = {
                row["game_id"]: role for role in ("train", "validation")
                for row in proof_sidecar[role]
            }
            role_by_cluster = {}
            cluster_counts = {}
            for row in records:
                role = role_by_game[row["game_id"]]
                cluster = row["opening_cluster_id"]
                cluster_counts[cluster] = cluster_counts.get(cluster, 0) + 1
                if cluster in role_by_cluster:
                    self.assertEqual(role_by_cluster[cluster], role)
                else:
                    role_by_cluster[cluster] = role
            repeated = [cluster for cluster, count in cluster_counts.items() if count > 1]
            self.assertTrue(repeated)
            proof = verify_split_membership(train, validation, manifest)
            self.assertEqual(proof["train_opening_clusters"] + proof["validation_opening_clusters"],
                             len(cluster_counts))

    def test_legacy_labels_require_explicitly_classified_or_rejected_policy(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            labels, provenance, _ = self.make_fixture(root)
            with self.assertRaisesRegex(ValueError, "legacy teacher labels"):
                prepare_dataset(labels, provenance, root / "t.nnd", root / "v.nnd",
                                root / "reject.json", legacy_policy="reject")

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
