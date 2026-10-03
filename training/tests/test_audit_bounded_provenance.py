import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import chess
import torch

from training.nnue.audit import _capture_pairs, _probe, main as audit_main
from training.nnue.dataset import PositionRecord, read_dataset, write_dataset
from training.nnue.model import NnueModel
from training.nnue.sample_positions import zobrist_key
from training.nnue.spec import FEATURE_COUNT


class ConstantModel:
    def __call__(self, white, black, turn):
        return torch.tensor([0.1])


def path_rows():
    rows = []
    parents = [chess.Board()]
    advanced = chess.Board()
    advanced.push_uci("e2e4"); advanced.push_uci("d7d5")
    parents.append(advanced)
    for parent in parents:
        for first in parent.legal_moves:
            board = parent.copy(); board.push(first)
            lines = [[first]]
            lines.extend([first, second] for second in list(board.legal_moves)[:3])
            for line in lines:
                child = parent.copy()
                for move in line:
                    child.push(move)
                rows.append({"parent_fen": parent.fen(en_passant="fen"),
                             "parent_zobrist": zobrist_key(parent),
                             "moves": [move.uci() for move in line],
                             "fen": child.fen(en_passant="fen"), "zobrist": zobrist_key(child),
                             "target": 0.1})
    return rows


def oracle(rows, limit):
    """Independent full-retention reference: dedupe, hash, sort, take prefix."""
    seen, found = set(), {"capture": [], "quiet_move": [], "quiet_continuation": []}
    for row in rows:
        key = (row["parent_zobrist"], row["zobrist"])
        if key in seen:
            continue
        seen.add(key)
        board = chess.Board(row["parent_fen"])
        captured = False
        for uci in row["moves"]:
            move = chess.Move.from_uci(uci)
            captured |= board.is_capture(move)
            board.push(move)
        identity = {"parent_zobrist": row["parent_zobrist"], "child_zobrist": row["zobrist"],
                    "moves": row["moves"]}
        digest = hashlib.sha256(json.dumps(identity, sort_keys=True,
                                           separators=(",", ":")).encode()).hexdigest()
        category = "capture" if captured else ("quiet_continuation" if len(row["moves"]) > 1 else "quiet_move")
        found[category].append(digest)
    return {name: (sorted(values)[:limit], len(values)) for name, values in found.items()}


def make_records(count):
    records, start = [], chess.Board()
    for first in list(start.legal_moves):
        board = start.copy(); board.push(first)
        for second in board.legal_moves:
            child = board.copy(); child.push(second)
            if child.ep_square is not None:
                continue
            squares = bytearray(64)
            for square, piece in child.piece_map().items():
                squares[square] = piece.piece_type + (0 if piece.color else 6)
            rights = (int(child.has_kingside_castling_rights(chess.WHITE))
                      | int(child.has_queenside_castling_rights(chess.WHITE)) << 1
                      | int(child.has_kingside_castling_rights(chess.BLACK)) << 2
                      | int(child.has_queenside_castling_rights(chess.BLACK)) << 3)
            records.append(PositionRecord(zobrist_key(child), bytes(squares), int(child.turn), rights,
                                          -1,
                                          2, 0.1, 1))
    by_key = {r.zobrist: r for r in records}
    return list(by_key.values())[:count]


class BoundedSelectionTest(unittest.TestCase):
    def test_capture_selection_matches_full_retention_oracle(self):
        rows = path_rows()
        rows.append(dict(rows[0])); rows.insert(5, dict(rows[9]))  # duplicate keys are skipped
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "paths.jsonl"
            source.write_text("".join(json.dumps(row) + "\n" for row in rows))
            for limit in (1, 4, 7, 10_000):
                report = _capture_pairs(ConstantModel(), source, limit=limit)["categories"]
                expected = oracle(rows, limit)
                for category, (ids, available) in expected.items():
                    with self.subTest(limit=limit, category=category):
                        self.assertEqual([p["path_sha256"] for p in report[category]["paths"]], ids)
                        self.assertEqual(report[category]["available_candidates"], available)
                        self.assertEqual(report[category]["count"], len(ids))
            self.assertTrue(all(expected[c][1] for c in expected))

    def test_capture_retention_is_bounded_by_limit(self):
        import heapq
        import training.nnue.audit as audit
        sizes = []
        real_push = heapq.heappush

        def tracking_push(heap, item):
            real_push(heap, item)
            sizes.append(len(heap))

        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "paths.jsonl"
            source.write_text("".join(json.dumps(row) + "\n" for row in path_rows()))
            with patch.object(audit.heapq, "heappush", tracking_push):
                report = _capture_pairs(ConstantModel(), source, limit=2)
        self.assertTrue(sizes)
        self.assertLessEqual(max(sizes), 2)
        self.assertTrue(all(c["available_candidates"] > 2 and c["count"] == 2
                            for c in report["categories"].values()))

    def test_probe_matches_sorted_prefix_and_rejects_empty(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "train.nnd"
            records = make_records(40)
            write_dataset(path, records)
            for size in (1, 5, 40, 100):
                expected = sorted(read_dataset(path), key=lambda row: row.zobrist)[:size]
                self.assertEqual(_probe(path, size), expected)
            with self.assertRaisesRegex(ValueError, "empty"):
                _probe(path, 0)


def toy_audit_inputs(root):
    records = make_records(3)
    train = root / "train.nnd"
    write_dataset(train, records)
    labels, membership, dataset = root / "labels.jsonl", root / "membership.json", root / "dataset.json"
    labels.write_bytes(b"labels\n"); membership.write_bytes(b"membership\n")
    dataset.write_text(json.dumps({
        "inputs": {"labeled_positions": {"path": "labels.jsonl", "sha256": "0" * 64}},
        "split_membership": {"path": "membership.json", "sha256": "0" * 64},
        "outputs": {"train": {"path": "train.nnd", "sha256": "0" * 64}}}))
    config = {"feature_count": FEATURE_COUNT, "accumulator_size": 4, "hidden_size": 4, "batch_size": 2}
    checkpoint = root / "model.pt"
    torch.save({"model_state_dict": NnueModel(FEATURE_COUNT, 4, 4).state_dict(),
                "metadata": {"config": config, "dataset_manifest": {"path": "dataset.json",
                                                                    "sha256": "0" * 64}}}, checkpoint)
    return checkpoint, train, labels, membership, dataset


class AuditProvenanceCollisionTest(unittest.TestCase):
    def test_audit_report_cannot_overwrite_transitive_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint, train, labels, membership, dataset = toy_audit_inputs(root)
            (root / "link.json").symlink_to(membership)
            protected = (checkpoint, train, labels, membership, dataset)
            before = {path: path.read_bytes() for path in protected}
            for output in (labels, membership, dataset, root / "sub" / ".." / "labels.jsonl",
                           root / "link.json", checkpoint):
                with self.subTest(output=str(output)), patch("sys.stderr"):
                    result = audit_main([str(checkpoint), str(train), "--output", str(output)])
                    self.assertEqual(result, 1)
                    for path, data in before.items():
                        self.assertEqual(path.read_bytes(), data)
            self.assertFalse(list(root.glob(".*.tmp")))

    def test_audit_publishes_to_distinct_output_and_keeps_history(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint, train, labels, membership, dataset = toy_audit_inputs(root)
            output = root / "audit.json"
            with patch("sys.stdout"):
                self.assertEqual(audit_main([str(checkpoint), str(train), "--probe-size", "2",
                                             "--output", str(output)]), 0)
            self.assertEqual(json.loads(output.read_text())["audit_version"], 1)
            self.assertEqual(labels.read_bytes(), b"labels\n")


if __name__ == "__main__":
    unittest.main()
