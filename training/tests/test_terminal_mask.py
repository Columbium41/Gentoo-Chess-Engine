import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import chess
import chess.pgn

from training.nnue.dataset import write_dataset
from training.nnue.prepare_experiment import prepare_fixed_split
from training.nnue.sample_positions import _phase, zobrist_key
from training.nnue.terminal_mask import (
    build_terminal_mask, classify_board, load_terminal_mask, write_terminal_mask,
)
from training.tests.test_nnue_experiments import CONTRACT, nnd_records


SHUFFLE = "g1f3 g8f6 f3g1 f6g8 g1f3 g8f6 f3g1 f6g8".split()
FOOLS_MATE = "f2f3 e7e5 g2g4 d8h4".split()


def _material_balance(board):
    values = {chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330, chess.ROOK: 500, chess.QUEEN: 900}
    return sum(values.get(p.piece_type, 0) * (1 if p.color else -1) for p in board.piece_map().values())


class ClassifyBoardTest(unittest.TestCase):
    def test_terminal_categories_use_rules_not_targets_or_material(self):
        mate = chess.Board()
        for move in FOOLS_MATE:
            mate.push_uci(move)
        self.assertEqual(classify_board(mate, history="verified"), ("checkmate", ["checkmate"]))

        stalemate = chess.Board("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1")
        self.assertNotEqual(_material_balance(stalemate), 0)
        self.assertEqual(classify_board(stalemate, history="not_required"),
                         ("automatic_draw", ["stalemate"]))
        bishop = chess.Board("8/8/4k3/8/8/2B5/4K3/8 w - - 0 1")
        self.assertEqual(_material_balance(bishop), 330)
        self.assertEqual(classify_board(bishop, history="not_required"),
                         ("automatic_draw", ["insufficient_material"]))

        rook = "8/8/4k3/8/8/2R5/4K3/8 w - - {} 80"
        self.assertEqual(classify_board(chess.Board(rook.format(100)), history="unknown"),
                         ("claimable_draw", ["fifty_move_claim"]))
        self.assertEqual(classify_board(chess.Board(rook.format(99)), history="unknown"),
                         ("claimable_draw", ["fifty_move_claim_by_move"]))
        self.assertEqual(classify_board(chess.Board(rook.format(150)), history="unknown")[0],
                         "automatic_draw")
        self.assertIn("seventyfive_move", classify_board(chess.Board(rook.format(150)),
                                                         history="unknown")[1])
        self.assertEqual(classify_board(chess.Board(rook.format(3)), history="not_required"),
                         ("nonterminal", []))
        self.assertEqual(classify_board(chess.Board(rook.format(20)), history="unknown"),
                         ("history_unknown", ["history_unknown"]))

    def test_repetition_requires_replayed_history(self):
        board = chess.Board()
        for move in SHUFFLE:
            board.push_uci(move)
        self.assertEqual(classify_board(board, history="verified"),
                         ("claimable_draw", ["threefold_repetition_claim"]))
        fen_only = chess.Board(board.fen())
        self.assertEqual(classify_board(fen_only, history="unknown")[0], "history_unknown")
        board.pop()
        self.assertEqual(classify_board(board, history="verified"),
                         ("claimable_draw", ["threefold_repetition_claim_by_move"]))
        for _ in range(5):
            board.push_uci("f6g8"); board.push_uci("g1f3"); board.push_uci("g8f6"); board.push_uci("f3g1")
        board.push_uci("f6g8")
        status, reasons = classify_board(board, history="verified")
        self.assertEqual(status, "automatic_draw")
        self.assertIn("fivefold_repetition", reasons)


def _pgn_game(game_id, moves, fen=None):
    game = chess.pgn.Game()
    game.headers["GameId"] = game_id
    board = chess.Board(fen) if fen else chess.Board()
    if fen:
        game.setup(board)
    node = game
    for move in moves:
        node = node.add_variation(chess.Move.from_uci(move))
    return str(game) + "\n\n"


def _label(game_id, board, ply, target=0.0):
    return {"game_id": game_id, "root_game_id": game_id, "fen": board.fen(en_passant="fen"),
            "zobrist": zobrist_key(board), "ply": ply, "source": 1, "phase": _phase(board, ply),
            "target": target, "target_scale": .01}


class TerminalMaskSidecarTest(unittest.TestCase):
    def _fixture(self, root):
        custom = "8/8/4k3/8/8/2R5/4K3/8 w - - 10 60"
        (root / "games.pgn").write_text(
            _pgn_game("shuffle", SHUFFLE) + _pgn_game("fools", FOOLS_MATE)
            + _pgn_game("quiet", ["e2e4", "e7e5", "g1f3"])
            + _pgn_game("custom", ["c3c4", "e6d6"], fen=custom))
        rows = {"train": [], "validation": []}
        board = chess.Board()
        for ply, move in enumerate(SHUFFLE, 1):
            board.push_uci(move)
            if ply in (1, 7, 8):
                rows["train"].append(_label("shuffle", board.copy(stack=False), ply, .1))
        board = chess.Board()
        for move in FOOLS_MATE:
            board.push_uci(move)
        rows["train"].append(_label("fools", board, 4, -1.0))
        rows["train"].append(_label("insufficient", chess.Board("8/8/4k3/8/8/2B5/4K3/8 w - - 0 1"), 0))
        rows["train"].append(_label("missing", chess.Board("8/8/4k3/8/8/2Q5/4K3/8 w - - 12 70"), 30, .9))
        board = chess.Board()
        for ply, move in enumerate(["e2e4", "e7e5"], 1):
            board.push_uci(move)
        rows["validation"].append(_label("quiet", board, 2, 0.0))
        board = chess.Board(custom); board.push_uci("c3c4")
        rows["validation"].append(_label("custom", board, 1, .8))
        records = rows["train"] + rows["validation"]
        labels = root / "labels.jsonl"
        labels.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in records))
        provenance = root / "labels.manifest.json"
        provenance.write_text(json.dumps({
            "output_sha256": hashlib.sha256(labels.read_bytes()).hexdigest(),
            "record_count": len(records), "score_contract": CONTRACT,
            "teacher": {"identity": {"name": "legacy"}, "score_contract": CONTRACT}}))
        write_dataset(root / "ref-train.nnd", nnd_records(rows["train"]))
        write_dataset(root / "ref-validation.nnd", nnd_records(rows["validation"]))
        out = root / "prepared"
        prepare_fixed_split(labels, provenance, root / "ref-train.nnd", root / "ref-validation.nnd",
                            out / "train.nnd", out / "validation.nnd", out / "dataset.manifest.json")
        return out, root / "games.pgn"

    def test_sidecar_classifies_rows_and_binds_identities(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            out, pgn = self._fixture(root)
            sidecar = root / "terminal-mask.json"
            payload = write_terminal_mask(out / "dataset.manifest.json", [pgn], sidecar)
            train = load_terminal_mask(sidecar, "train", out / "train.nnd",
                                       dataset_manifest=out / "dataset.manifest.json")
            by_game = {}
            for row, item in train.excluded.items():
                by_game[(item["game_id"], item["ply"])] = (item["status"], item["reasons"], item["history"])
            self.assertEqual(by_game[("shuffle", 8)],
                             ("claimable_draw", ["threefold_repetition_claim"], "verified"))
            self.assertEqual(by_game[("shuffle", 7)],
                             ("claimable_draw", ["threefold_repetition_claim_by_move"], "verified"))
            self.assertEqual(by_game[("fools", 4)][0], "checkmate")
            self.assertEqual(by_game[("insufficient", 0)][:2],
                             ("automatic_draw", ["insufficient_material"]))
            self.assertEqual(by_game[("missing", 30)][0], "history_unknown")
            self.assertNotIn(("shuffle", 1), by_game)
            self.assertEqual(sum(train.eligible), 1)
            self.assertEqual(payload["splits"]["train"]["counts"]["history_game_missing"], 1)

            validation = load_terminal_mask(sidecar, "validation", out / "validation.nnd")
            items = {item["game_id"]: item for item in validation.excluded.values()}
            self.assertEqual(set(items), {"custom"})
            self.assertEqual(items["custom"]["history"], "partial")
            quiet_row = next(row for row in range(len(validation)) if row not in validation.excluded)
            self.assertTrue(validation.is_eligible(quiet_row, validation.zobrists[quiet_row]))
            self.assertEqual(payload["splits"]["validation"]["counts"]["eligible_zero_target"], 1)
            with self.assertRaisesRegex(ValueError, "does not match"):
                validation.is_eligible(quiet_row, validation.zobrists[quiet_row] ^ 1)

            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                load_terminal_mask(sidecar, "train", out / "validation.nnd")
            with self.assertRaisesRegex(ValueError, "different dataset manifest"):
                load_terminal_mask(sidecar, "train", out / "train.nnd",
                                   dataset_manifest=root / "labels.manifest.json")
            with self.assertRaisesRegex(ValueError, "refusing to overwrite"):
                write_terminal_mask(out / "dataset.manifest.json", [pgn], sidecar)

    def test_missing_history_fail_policy_aborts(self):
        with tempfile.TemporaryDirectory() as temporary:
            out, pgn = self._fixture(Path(temporary))
            with self.assertRaisesRegex(ValueError, "needs unavailable game history"):
                build_terminal_mask(out / "dataset.manifest.json", [pgn], missing_history="fail")


if __name__ == "__main__":
    unittest.main()
