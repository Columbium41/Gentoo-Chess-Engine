import json
import tempfile
import unittest
from pathlib import Path

import chess
import torch

from training.nnue.audit import _color_mirror
from training.nnue.dataset import PositionRecord, read_dataset, write_dataset
from training.nnue.features import feature_indices
from training.nnue.manifest import _validated_record, verify_split_membership
from training.nnue.mirror_augment import (
    augment_training_records, evaluate_mirror_probes, freeze_mirror_probes, mirror_delta_summary,
    mirror_label_row, mirror_record, output_scale_from_config, prepare_mirror_augmented_dataset,
    verify_probe_document,
)
from training.nnue.model import NnueModel
from training.nnue.sample_positions import zobrist_key
from training.nnue.spec import FEATURE_COUNT
from training.tests.test_nnue_experiments import labels_fixture, nnd_records


def record_from_board(board, target=0.3, ply=7, source=1):
    squares = bytearray(64)
    for square, piece in board.piece_map().items():
        squares[square] = piece.piece_type + (0 if piece.color else 6)
    rights = (int(board.has_kingside_castling_rights(chess.WHITE))
              | int(board.has_queenside_castling_rights(chess.WHITE)) << 1
              | int(board.has_kingside_castling_rights(chess.BLACK)) << 2
              | int(board.has_queenside_castling_rights(chess.BLACK)) << 3)
    return PositionRecord(zobrist_key(board), bytes(squares), int(board.turn), rights,
                          -1 if board.ep_square is None else board.ep_square, ply, target, source)


CASES = {
    # Asymmetric partial castling rights: white K-side, black Q-side only.
    "castling": "r3k2r/pppq1ppp/2n2n2/3pp3/3PP3/2N2N2/PPPQ1PPP/R3K2R w Kq - 4 9",
    # Black to move with a legal en passant capture on e3.
    "en_passant": "rnbqkbnr/ppp1pppp/8/8/3pP3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 3",
    # White pawn ready to promote (with capture-promotion), black pawn on its 2nd rank.
    "promotion": "1r2k3/P7/8/8/8/8/6p1/4K2R w K - 0 40",
}


class MirrorTransformTest(unittest.TestCase):
    def test_record_mirror_matches_python_chess_and_keeps_stm_target(self):
        for name, fen in CASES.items():
            with self.subTest(name):
                board = chess.Board(fen)
                record = record_from_board(board)
                mirrored = mirror_record(record)
                self.assertEqual(mirrored, record_from_board(board.mirror()))
                self.assertEqual(mirrored.target, record.target)
                self.assertEqual(mirrored.ply, record.ply)
                self.assertEqual(mirrored.side_to_move, 1 - record.side_to_move)
                self.assertEqual(mirror_record(mirrored), record)
                # The feature contract: perspectives swap exactly, so a perfectly
                # symmetric evaluator sees identical side-to-move inputs.
                left, right = feature_indices(board), feature_indices(board.mirror())
                self.assertEqual((left[0], left[1]), (right[1], right[0]))

    def test_castling_en_passant_and_promotion_transform_correctly(self):
        castling = mirror_record(record_from_board(chess.Board(CASES["castling"])))
        self.assertEqual(castling.castling_rights, 0b0110)  # white O-O-O (2) + black O-O (4)
        self.assertEqual(castling.side_to_move, 0)

        ep_board = chess.Board(CASES["en_passant"])
        ep = mirror_record(record_from_board(ep_board))
        self.assertEqual(ep.en_passant_square, chess.E6)
        self.assertEqual(ep.side_to_move, 1)
        mirrored_ep = chess.Board(ep_board.mirror().fen())
        self.assertIn(chess.Move.from_uci("d5e6"), mirrored_ep.legal_moves)
        self.assertEqual(ep.zobrist, zobrist_key(mirrored_ep))

        promo_board = chess.Board(CASES["promotion"])
        promo = mirror_record(record_from_board(promo_board))
        self.assertEqual(promo.board[chess.A2], 7)   # black pawn about to promote
        self.assertEqual(promo.board[chess.G7], 1)   # white pawn on its 7th rank
        self.assertEqual(promo.castling_rights, 4)  # black O-O
        mirrored_promo = promo_board.mirror()
        expected = {chess.Move(m.from_square ^ 56, m.to_square ^ 56, m.promotion)
                    for m in promo_board.legal_moves}
        self.assertEqual(set(mirrored_promo.legal_moves), expected)
        self.assertIn(chess.Move.from_uci("a2b1q"), mirrored_promo.legal_moves)

    def test_label_row_mirror_validates_under_the_handoff_contract(self):
        for name, fen in CASES.items():
            with self.subTest(name):
                board = chess.Board(fen)
                from training.nnue.sample_positions import _phase
                row = {"game_id": "g", "root_game_id": "r", "opening_cluster_id": "c",
                       "fen": board.fen(en_passant="fen"), "zobrist": zobrist_key(board),
                       "ply": 7, "source": 1, "phase": _phase(board, 7), "target": 0.3,
                       "target_scale": 0.01, "teacher_score": {"kind": "cp", "value": 120},
                       "teacher_score_cp": 120, "teacher_depth": 8}
                meta, original = _validated_record(row, 1, 0.01, {"score_contract": {}})
                mirrored_row = mirror_label_row(row)
                mirrored_meta, mirrored = _validated_record(mirrored_row, 1, 0.01,
                                                            {"score_contract": {}})
                self.assertEqual(mirrored, mirror_record(original))
                for key in ("game_id", "root_game_id", "opening_cluster_id", "phase"):
                    self.assertEqual(mirrored_meta[key], meta[key])
                self.assertEqual(mirrored_row["teacher_score_cp"], 120)
                self.assertEqual(mirrored_row["augmentation"]["source_zobrist"], row["zobrist"])


class MirrorReportingTest(unittest.TestCase):
    def test_summary_reports_both_units_and_applies_runtime_tolerance(self):
        summary = mirror_delta_summary([0.01, 0.07314, 0.38924], 100.0, 2.0)
        self.assertAlmostEqual(summary["normalized"]["max_abs_delta"], 0.38924)
        self.assertAlmostEqual(summary["runtime"]["max_abs_delta"], 38.924)
        self.assertAlmostEqual(summary["runtime"]["mean_abs_delta"],
                               100 * summary["normalized"]["mean_abs_delta"])
        self.assertEqual(summary["max_abs_delta"], summary["normalized"]["max_abs_delta"])
        self.assertEqual(summary["tolerance"]["status"], "fail")
        self.assertEqual(summary["tolerance"]["exceeding"], 2)
        self.assertEqual(summary["tolerance"]["within"], 1)
        passing = mirror_delta_summary([0.01, 0.02], 100.0, 2.0)
        self.assertEqual(passing["tolerance"]["status"], "pass")
        boundary = mirror_delta_summary([0.02], 100.0, 2.0)  # exactly at tolerance passes
        self.assertEqual(boundary["tolerance"]["status"], "pass")
        unknown = mirror_delta_summary([0.5], None, 2.0)
        self.assertIsNone(unknown["runtime"])
        self.assertEqual(unknown["tolerance"]["status"], "not_evaluated")
        self.assertEqual(output_scale_from_config({"dataset_target_scale": 0.01}), 100.0)
        self.assertIsNone(output_scale_from_config({}))

    def test_audit_color_mirror_uses_checkpoint_scale(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "probe.nnd"
            boards = [chess.Board(fen) for fen in CASES.values()]
            write_dataset(path, [record_from_board(board) for board in boards])
            torch.manual_seed(1)
            model = NnueModel(FEATURE_COUNT, 4, 4)
            report = _color_mirror(model, {"set": path}, output_scale=100.0,
                                   tolerance_runtime=1e-9)["set"]
            with torch.no_grad():
                expected = [abs(float(model([feature_indices(b)[0]], [feature_indices(b)[1]], b.turn))
                                - float(model([feature_indices(b.mirror())[0]],
                                              [feature_indices(b.mirror())[1]], b.mirror().turn)))
                            for b in boards]
            self.assertAlmostEqual(report["normalized"]["max_abs_delta"], max(expected))
            self.assertAlmostEqual(report["runtime"]["max_abs_delta"], 100 * max(expected), places=4)
            self.assertEqual(report["tolerance"]["runtime_units"], 1e-9)
            self.assertIn(report["tolerance"]["status"], {"pass", "fail"})
            self.assertEqual(report["tolerance"]["status"],
                             "fail" if 100 * max(expected) > 1e-9 else "pass")

    def test_frozen_probes_are_hashed_and_tamper_evident(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "heldout.nnd"
            write_dataset(path, [record_from_board(chess.Board(fen)) for fen in CASES.values()])
            document = freeze_mirror_probes({"master": path}, limit=2)
            self.assertEqual(document["sets"]["master"]["count"], 2)
            verify_probe_document(document)
            again = freeze_mirror_probes({"master": path}, limit=2)
            self.assertEqual(again["content_sha256"], document["content_sha256"])
            model = NnueModel(FEATURE_COUNT, 4, 4)
            result = evaluate_mirror_probes(model, document, 100.0)
            self.assertAlmostEqual(result["master"]["runtime"]["mean_abs_delta"],
                                   100 * result["master"]["normalized"]["mean_abs_delta"])
            self.assertIn("by_original_side_to_move", result["master"])
            tampered = json.loads(json.dumps(document))
            tampered["sets"]["master"]["probes"][0]["mirrored_fen"] = chess.Board().fen()
            with self.assertRaises(ValueError):
                verify_probe_document(tampered)


class MirrorAugmentationTest(unittest.TestCase):
    def test_augmentation_is_training_only_and_preserves_split(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            labels, provenance, rows = labels_fixture(root)
            train, valid = root / "reference-train.nnd", root / "reference-validation.nnd"
            write_dataset(train, nnd_records(rows[:6]))
            write_dataset(valid, nnd_records(rows[6:]))
            original_validation = valid.read_bytes()
            # A heldout containing the mirror of one training row must block that mirror.
            blocked = mirror_record(nnd_records(rows[:1])[0])
            heldout = root / "challenge.nnd"
            write_dataset(heldout, [blocked])
            out = root / "mirror"
            result = prepare_mirror_augmented_dataset(
                labels, provenance, train, valid, out, excluded_heldouts={"challenge": heldout})
            self.assertEqual((out / "validation.nnd").read_bytes(), original_validation)
            self.assertEqual(result["records"]["validation"], 6)
            self.assertEqual(result["records"]["train"], 6 + 5)
            policy = json.loads((out / "augmentation.json").read_text())
            self.assertEqual(policy["mirrored_records"], 5)
            self.assertEqual(policy["skipped"]["collides_with_source_or_heldout"], 1)
            augmented = list(read_dataset(out / "train.nnd"))
            original_keys = {r.zobrist for r in nnd_records(rows[:6])}
            validation_keys = {r.zobrist for r in read_dataset(valid)}
            mirrors = [r for r in augmented if r.zobrist not in original_keys]
            self.assertNotIn(blocked.zobrist, {r.zobrist for r in augmented})
            self.assertFalse({r.zobrist for r in augmented} & validation_keys)
            by_key = {r.zobrist: r for r in nnd_records(rows[:6])}
            for record in mirrors:
                source = mirror_record(record)  # involution recovers the training source
                self.assertIn(source.zobrist, by_key)
                self.assertAlmostEqual(record.target, by_key[source.zobrist].target, delta=1e-7)
            # Interleaved order: each source is immediately followed by its mirror.
            self.assertEqual(augmented[0].zobrist, nnd_records(rows[:1])[0].zobrist)
            self.assertEqual(augmented[1].zobrist, nnd_records(rows[1:2])[0].zobrist)
            self.assertEqual(augmented[2], mirror_record(augmented[1]))
            proof = verify_split_membership(out / "train.nnd", out / "validation.nnd",
                                            out / "dataset.manifest.json")
            self.assertEqual(proof["train_records"], 11)
            self.assertEqual(proof["train_root_games"], 1)
            members = json.loads((out / "dataset.manifest.membership.json").read_text())
            source_game = {row["zobrist"]: row["game_id"] for row in rows[:6]}
            mirror_games = {entry["zobrist"]: entry["game_id"] for entry in members["train"]}
            for record in mirrors:
                self.assertEqual(mirror_games[record.zobrist],
                                 source_game[mirror_record(record).zobrist])

            from training.nnue.train import train_model
            report = train_model(out / "train.nnd", out / "validation.nnd",
                                 out / "dataset.manifest.json", root / "ckpt" / "m.pt",
                                 epochs=1, batch_size=4, seed=53, accumulator_size=4,
                                 hidden_size=4, allow_fixture=True)
            self.assertEqual(report["validation"]["count"], 6)

    def test_augment_records_skips_existing_keys(self):
        board = chess.Board(CASES["castling"])
        record = record_from_board(board)
        mirrored = mirror_record(record)
        output, pairs, skipped = augment_training_records([record, mirrored], set())
        self.assertEqual(output, [record, mirrored])
        self.assertEqual(pairs, {})
        self.assertEqual(skipped["collides_with_source_or_heldout"], 2)


if __name__ == "__main__":
    unittest.main()
