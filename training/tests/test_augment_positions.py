import hashlib
import json
import subprocess
import tempfile
import unittest
from pathlib import Path

import chess

from training.nnue.sample_positions import _phase, zobrist_key


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "training" / "augment_positions.py"


def position_record(fen=chess.STARTING_FEN, *, game_id="game-a", ply=0, **extra):
    board = chess.Board(fen)
    return {
        "game_id": game_id,
        "fen": board.fen(en_passant="fen"),
        "ply": ply,
        "zobrist": zobrist_key(board),
        "source": 1,
        "phase": _phase(board, ply),
        **extra,
    }


class AugmentPositionsTest(unittest.TestCase):
    def test_descendants_replay_with_root_provenance_and_no_inherited_labels(self):
        from training.augment_positions import augment_records

        root = position_record(
            game_id="root-game",
            root_game_id="original-root-game",
            opening_id="sicilian-v1",
            opening_cluster_id="sicilian-v1",
            teacher_score_cp=93,
            teacher_score={"kind": "cp", "value": 93},
            target=0.12,
            target_scale=1.0,
            teacher_depth=16,
            custom_label="discard me",
        )

        descendants = augment_records([root], seed=17)

        self.assertTrue(descendants)
        self.assertEqual(descendants, augment_records([root], seed=17))
        self.assertLessEqual(len(descendants), 4)
        self.assertEqual(len({record["zobrist"] for record in descendants}), len(descendants))
        root_board = chess.Board(root["fen"])
        first_moves = {record["moves"][0] for record in descendants}
        self.assertEqual(len(first_moves), 2)
        self.assertTrue(all(
            not root_board.is_capture(chess.Move.from_uci(move))
            for move in first_moves
        ))
        for descendant in descendants:
            self.assertEqual(descendant["game_id"], root["game_id"])
            self.assertEqual(descendant["root_game_id"], "original-root-game")
            self.assertEqual(descendant["opening_cluster_id"], "sicilian-v1")
            self.assertEqual(descendant["parent_fen"], root["fen"])
            self.assertEqual(descendant["parent_zobrist"], root["zobrist"])
            self.assertEqual(descendant["source"], 3)
            self.assertEqual(len(descendant["moves"]), descendant["ply"] - root["ply"])
            self.assertIn(len(descendant["moves"]), (1, 2))
            for key in ("teacher_score_cp", "teacher_score", "target", "target_scale",
                        "teacher_depth", "custom_label"):
                self.assertNotIn(key, descendant)

            board = chess.Board(root["fen"])
            for uci in descendant["moves"]:
                move = chess.Move.from_uci(uci)
                self.assertIn(move, board.legal_moves)
                board.push(move)
            self.assertEqual(descendant["fen"], board.fen(en_passant="fen"))
            self.assertEqual(descendant["zobrist"], zobrist_key(board))
            self.assertEqual(descendant["phase"], _phase(board, descendant["ply"]))

    def test_parent_cap_is_seeded_and_independent_of_input_order(self):
        from training.augment_positions import augment_records

        roots = [
            position_record(game_id="root-a"),
            position_record(
                "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1",
                game_id="root-b",
            ),
        ]
        descendants = augment_records(roots, seed=0, max_parents=1)

        self.assertTrue(descendants)
        self.assertEqual(descendants, augment_records(roots, seed=0, max_parents=1))
        self.assertEqual(descendants, augment_records(roots[::-1], seed=0, max_parents=1))
        retained_game_ids = {record["game_id"] for record in descendants}
        self.assertEqual(len(retained_game_ids), 1)
        selected_game_id = next(iter(retained_game_ids))
        selected_root = next(root for root in roots if root["game_id"] == selected_game_id)
        for descendant in descendants:
            self.assertEqual(descendant["parent_fen"], selected_root["fen"])
            self.assertEqual(descendant["parent_zobrist"], selected_root["zobrist"])
            board = chess.Board(selected_root["fen"])
            for uci in descendant["moves"]:
                move = chess.Move.from_uci(uci)
                self.assertIn(move, board.legal_moves)
                board.push(move)
            self.assertEqual(descendant["fen"], board.fen(en_passant="fen"))
            self.assertEqual(descendant["zobrist"], zobrist_key(board))

    def test_selects_highest_value_capture_and_a_seeded_quiet_branch(self):
        from training.augment_positions import augment_records

        root = position_record("7k/8/8/3pq3/2P5/8/8/4R1K1 w - - 0 1")

        descendants = augment_records([root], seed=2)
        first_moves = {record["moves"][0] for record in descendants}

        self.assertIn("e1e5", first_moves)  # rook takes the queen, not c4xd5
        self.assertEqual(len(first_moves), 2)
        self.assertTrue(any(not chess.Board(root["fen"]).is_capture(
            chess.Move.from_uci(move)) for move in first_moves))

    def test_capture_replies_are_followed_and_excluded_first_ply_is_traversed(self):
        from training.augment_positions import augment_records

        root = position_record("7k/8/2b5/3p4/4P3/8/8/4K3 w - - 0 1")
        first = chess.Board(root["fen"])
        first.push_uci("e4d5")
        first_key = zobrist_key(first)

        descendants = augment_records([root], seed=4, excluded_keys=(first_key,))

        two_ply = [record for record in descendants if len(record["moves"]) == 2]
        self.assertTrue(any(record["moves"] == ["e4d5", "c6d5"] for record in two_ply))
        self.assertNotIn(first_key, {record["zobrist"] for record in descendants})

    def test_en_passant_and_promotion_captures_are_in_capture_branches(self):
        from training.augment_positions import augment_records

        en_passant = position_record("7k/8/8/3pP3/8/8/8/7K w - d6 0 1", ply=3)
        promotion = position_record("r6k/1P6/8/8/8/8/8/7K w - - 0 1", ply=10)

        ep_descendants = augment_records([en_passant], seed=5)
        promotion_descendants = augment_records([promotion], seed=5)

        self.assertIn("e5d6", {record["moves"][0] for record in ep_descendants})
        promotion_moves = {record["moves"][0] for record in promotion_descendants}
        self.assertTrue(any(move.startswith("b7a8") and move[-1] in "qrbn"
                            for move in promotion_moves))
        for record in promotion_descendants:
            self.assertEqual(record["phase"], _phase(
                chess.Board(record["fen"]), record["ply"]))

    def test_input_and_excluded_keys_are_deduplicated_globally(self):
        from training.augment_positions import augment_records

        root = position_record(game_id="first")
        same_position = position_record(game_id="second")
        after_e4 = chess.Board(root["fen"])
        after_e4.push_uci("e2e4")
        input_position = position_record(
            after_e4.fen(en_passant="fen"), game_id="already-input", ply=1
        )

        descendants = augment_records([root, same_position, input_position], seed=9)

        keys = [record["zobrist"] for record in descendants]
        self.assertEqual(len(keys), len(set(keys)))
        self.assertNotIn(root["zobrist"], keys)
        self.assertNotIn(input_position["zobrist"], keys)
        self.assertTrue(all(record["game_id"] in {"first", "second", "already-input"}
                            for record in descendants))

    def test_rejects_invalid_records_policy_and_excluded_keys(self):
        from training.augment_positions import augment_records

        valid = position_record()
        invalid_records = (
            {**valid, "game_id": ""},
            {**valid, "fen": "not a fen"},
            {**valid, "ply": -1},
            {**valid, "ply": True},
            {**valid, "zobrist": valid["zobrist"] ^ 1},
            {**valid, "zobrist": -1},
            {**valid, "zobrist": 1 << 64},
        )
        for record in invalid_records:
            with self.subTest(record=record):
                with self.assertRaises(ValueError):
                    augment_records([record])
        for kwargs in ({"seed": 1.5}, {"max_parents": 0}, {"max_parents": True}):
            with self.subTest(kwargs=kwargs):
                with self.assertRaises(ValueError):
                    augment_records([valid], **kwargs)
        with self.assertRaises(ValueError):
            augment_records([valid], excluded_keys=(-1,))

    def test_generator_records_hashes_and_keeps_outputs_on_bad_input(self):
        from training.augment_positions import generate_augmentations

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            input_path = root / "input.jsonl"
            excluded_path = root / "excluded.jsonl"
            output_path = root / "output.jsonl"
            manifest_path = root / "manifest.json"
            input_record = position_record(game_id="disk-game")
            excluded_record = position_record(chess.STARTING_FEN, game_id="excluded")
            input_bytes = (json.dumps(input_record, sort_keys=True) + "\n").encode()
            excluded_bytes = (json.dumps(excluded_record, sort_keys=True) + "\n").encode()
            input_path.write_bytes(input_bytes)
            excluded_path.write_bytes(excluded_bytes)

            manifest = generate_augmentations(
                input_path, output_path, manifest_path, seed=8,
                exclude_positions=(excluded_path,),
            )
            output_bytes = output_path.read_bytes()
            repeated_manifest = generate_augmentations(
                input_path, output_path, manifest_path, seed=8,
                exclude_positions=(excluded_path,),
            )
            self.assertEqual(repeated_manifest, manifest)
            self.assertEqual(output_path.read_bytes(), output_bytes)

            saved = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(saved, manifest)
            self.assertEqual(manifest["input_sha256"], hashlib.sha256(input_bytes).hexdigest())
            self.assertEqual(
                manifest["exclusion_inputs"][0]["sha256"],
                hashlib.sha256(excluded_bytes).hexdigest(),
            )
            self.assertEqual(manifest["output_sha256"], hashlib.sha256(output_bytes).hexdigest())
            self.assertEqual(manifest["descendant_count"], len(output_bytes.splitlines()))
            self.assertTrue(manifest["sampled_parent_count"] <= manifest["input_parent_count"])
            self.assertEqual(manifest["run_record"]["invocation"]["source"], "reconstructed")
            self.assertIn("training/nnue/sample_positions.py",
                          "\n".join(manifest["run_record"]["code"]))

            output_path.write_bytes(b"previous output")
            manifest_path.write_bytes(b"previous manifest")
            input_path.write_text("{}\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                generate_augmentations(input_path, output_path, manifest_path)
            self.assertEqual(output_path.read_bytes(), b"previous output")
            self.assertEqual(manifest_path.read_bytes(), b"previous manifest")

    def test_cli_accepts_repeated_exclusions_and_distinct_paths_are_required(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            input_path = root / "input.jsonl"
            input_path.write_text(json.dumps(position_record()) + "\n", encoding="utf-8")
            excluded_a = root / "excluded-a.jsonl"
            excluded_b = root / "excluded-b.jsonl"
            excluded_a.write_text("", encoding="utf-8")
            excluded_b.write_text("", encoding="utf-8")
            result = subprocess.run(
                [
                    str(ROOT / "training" / ".venv" / "bin" / "python"),
                    str(SCRIPT), str(input_path), "--output", str(root / "out.jsonl"),
                    "--manifest", str(root / "manifest.json"), "--seed", "12",
                    "--max-parents", "1", "--exclude-positions", str(excluded_a),
                    "--exclude-positions", str(excluded_b),
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            saved = json.loads((root / "manifest.json").read_text())
            self.assertEqual(len(saved["exclusion_inputs"]), 2)
            self.assertEqual(saved["run_record"]["invocation"]["source"], "captured")

            from training.augment_positions import generate_augmentations

            with self.assertRaises(ValueError):
                generate_augmentations(input_path, input_path, root / "other.json")

            alias = root / "input-alias.jsonl"
            alias.symlink_to(input_path)
            with self.assertRaises(ValueError):
                generate_augmentations(input_path, alias, root / "alias-manifest.json")


if __name__ == "__main__":
    unittest.main()
