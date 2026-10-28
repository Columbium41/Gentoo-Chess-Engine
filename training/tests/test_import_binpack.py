"""Binpack import: hand-encoded chunks end to end, plus an optional real fixture.

The C++ tests need ``binpack_convert`` from a current build: set
``BINPACK_CONVERT`` (default ``build/binpack_convert``). The real-data test
also needs ``BINPACK_FIXTURE``, a byte prefix of a Stockfish binpack, e.g.
``curl -sL -r 0-2097151 -o head.binpack https://huggingface.co/datasets/
official-stockfish/master-binpacks/resolve/main/nodes5000pv2_UHO.binpack``.
"""

import json
import math
import os
import shutil
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

import chess
import numpy as np

from training.import_binpack import (ATTRIBUTION, BINPACK_SOURCE, _game_split,
                                     binpack_contract, default_converter, import_binpack)
from training.nnue.packed import PackedDataset
from training.nnue.sample_positions import zobrist_key


def _fold(value):
    """The format's signed-to-unsigned folding (sign in bit 0)."""
    bits = value & 0xFFFF
    if bits & 0x8000:
        bits ^= 0x7FFF
    return ((bits << 1) | (bits >> 15)) & 0xFFFF


def compress(board):
    """Test-side 24-byte compressed position."""
    occupied = 0
    nibbles = []
    for square in range(64):
        piece = board.piece_at(square)
        if piece is None:
            continue
        occupied |= 1 << square
        nibble = (piece.piece_type - 1) * 2 + (0 if piece.color else 1)
        if piece.piece_type == chess.KING and not piece.color and board.turn == chess.BLACK:
            nibble = 15
        elif piece.piece_type == chess.ROOK and board.castling_rights & (1 << square):
            nibble = 13 if piece.color else 14
        elif (piece.piece_type == chess.PAWN and board.ep_square is not None
              and square == board.ep_square + (8 if piece.color else -8)):
            nibble = 12
        nibbles.append(nibble)
    packed = bytearray(16)
    for index, nibble in enumerate(nibbles):
        packed[index // 2] |= nibble << (4 * (index % 2))
    return struct.pack(">Q", occupied) + bytes(packed)


def chain(fen, stem_move, score, ply, result, plies=0, movetext=b""):
    board = chess.Board(fen)
    return (compress(board) + struct.pack(">HHHHH", stem_move, _fold(score),
                                          ply | (_fold(result) << 14), board.halfmove_clock,
                                          plies) + bytes(movetext))


def chunk(payload):
    return b"BINP" + struct.pack("<I", len(payload)) + payload


def move16(from_square, to_square, kind=0, promotion=0):
    return (kind << 14) | (from_square << 8) | (to_square << 2) | promotion


START = chess.STARTING_FEN
# 1. e4 e5 2. Nf3 with scores 20, -25, 30 (bits derived in tests/binpack/binpack_test.cpp).
OPENING = chain(START, move16(12, 28), 20, 0, 1, 2, [0b01000010, 0b01011001, 0b01010000])
# e2-e4, ...dxe3 e.p., b8=Q with scores 0.
EN_PASSANT = chain("4k3/1P6/8/8/3p4/8/4P3/4K3 w - - 0 31", move16(12, 28), 0, 60, -1, 2,
                   [0b01000001, 0b11000000])
EXPECTED = [  # (fen before the move, move, score, result)
    (START, "e2e4", 20, 1),
    ("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1", "e7e5", -25, -1),
    ("rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2", "g1f3", 30, 1),
    ("4k3/1P6/8/8/3p4/8/4P3/4K3 w - - 0 31", "e2e4", 0, -1),
    ("4k3/1P6/8/8/3pP3/8/8/4K3 b - e3 0 31", "d4e3", 0, 1),
    ("4k3/1P6/8/8/8/4p3/8/4K3 w - - 0 32", "b7b8q", 0, -1),
]


def board_codes(board):
    codes = np.zeros(64, dtype=np.uint8)
    for square, piece in board.piece_map().items():
        codes[square] = piece.piece_type + (0 if piece.color else 6)
    return codes


class GameSplitTest(unittest.TestCase):
    def test_games_never_span_splits(self):
        games = np.repeat(np.arange(0, 4000, 10, dtype=np.uint64), 7)
        flags = _game_split(games, "x", 3, 0.3)
        self.assertEqual(len(flags), len(games))
        for offset in np.unique(games):
            self.assertEqual(len(set(flags[games == offset].tolist())), 1)
        self.assertTrue(0.15 < flags.mean() < 0.45)
        with self.assertRaises(ValueError):
            _game_split(games[::-1].copy(), "x", 3, 0.3)

    def test_contract_keeps_packed_requirements(self):
        contract = binpack_contract(328.0)
        self.assertEqual(contract["perspective"], "side_to_move")
        self.assertEqual(contract["target_units"], "normalized_evaluator_units")
        self.assertEqual(contract["uci_cp_conversion"], "score_cp = internal * 100 / 328")


CONVERTER = default_converter()


@unittest.skipUnless(CONVERTER.is_file(), f"needs {CONVERTER} (set BINPACK_CONVERT)")
class HandEncodedImportTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        # One complete chunk, a duplicate of the opening chain, then a chunk
        # cut off mid-payload like the end of a byte-prefix download.
        data = chunk(OPENING + EN_PASSANT) + chunk(OPENING) + chunk(OPENING)[:20]
        self.source = self.root / "hand.binpack"
        self.source.write_bytes(data)

    def tearDown(self):
        shutil.rmtree(self.root)

    def test_rows_labels_and_provenance(self):
        output = self.root / "packed"
        manifest = import_binpack(self.source, output, converter=CONVERTER, min_ply=0,
                                  keep_capture_moves=True, validation_fraction=0.5)
        data = PackedDataset(output)
        rows = data.rows(np.arange(data.manifest["records"]["total"]))
        self.assertEqual(len(rows["target"]), len(EXPECTED))
        for row, (fen, move, score, result) in enumerate(EXPECTED):
            board = chess.Board(fen)
            self.assertIn(chess.Move.from_uci(move), board.legal_moves)
            np.testing.assert_array_equal(rows["board"][row], board_codes(board))
            self.assertEqual(rows["side_to_move"][row], 1 if board.turn else 0)
            self.assertEqual(int(rows["zobrist"][row]), zobrist_key(board))
            self.assertEqual(int(rows["result"][row]), result)
            self.assertAlmostEqual(float(rows["target"][row]),
                                   math.tanh(score * 100 / 328 / 800), places=6)
            self.assertEqual(int(rows["source"][row]), BINPACK_SOURCE)
        summary = manifest["binpack_provenance"]["converter_summary"]
        self.assertEqual(summary["chunks"], 2)
        self.assertEqual(summary["chunks_truncated"], 1)
        self.assertEqual(summary["chunks_corrupt"], 0)
        self.assertEqual(summary["decoded"], 9)
        self.assertEqual(summary["dropped"]["duplicate"], 3)
        self.assertEqual(summary["games"], 3)
        self.assertEqual(manifest["records"]["duplicates_dropped"], 3)
        self.assertEqual(manifest["binpack_provenance"]["attribution"], ATTRIBUTION)
        self.assertEqual(manifest["shards"][0]["sha256"],
                         __import__("hashlib").sha256(self.source.read_bytes()).hexdigest())

        # Filters: the en-passant capture is dropped, and ply 16 drops the
        # opening game; the second import also excludes rows already packed.
        filtered = import_binpack(self.source, self.root / "quiet", converter=CONVERTER,
                                  min_ply=16)
        dropped = filtered["binpack_provenance"]["converter_summary"]["dropped"]
        self.assertEqual(dropped["capture_move"], 1)
        self.assertEqual(dropped["early_ply"], 6)
        self.assertEqual(filtered["records"]["total"], 2)
        with self.assertRaisesRegex(ValueError, "no positions"):
            import_binpack(self.source, self.root / "none", converter=CONVERTER, min_ply=16,
                           exclude_packed=[output])
        self.assertFalse((self.root / "none").exists())

    def test_corrupt_chunk_is_rejected(self):
        bad = bytearray(chunk(OPENING))
        bad[8 + 24] ^= 0xFF  # corrupt the stem move
        self.source.write_bytes(bytes(bad))
        with self.assertRaisesRegex(ValueError, "corrupt"):
            import_binpack(self.source, self.root / "bad", converter=CONVERTER, min_ply=0)
        self.assertFalse((self.root / "bad").exists())


FIXTURE = Path(os.environ.get("BINPACK_FIXTURE", "/nonexistent"))


@unittest.skipUnless(CONVERTER.is_file() and FIXTURE.is_file(),
                     "needs BINPACK_FIXTURE and the binpack_convert helper")
class RealFixtureTest(unittest.TestCase):
    def test_decoded_chains_match_python_chess(self):
        with tempfile.TemporaryDirectory() as directory:
            dump = Path(directory) / "dump.tsv"
            subprocess.run([str(CONVERTER), "--input", str(FIXTURE), "--dump", str(dump),
                            "--dump-limit", "20000"], check=True, capture_output=True)
            previous = None
            stems = 0
            for line in dump.read_text().splitlines():
                _, index, fen, uci, _, ply, result, key, _ = line.split("\t")
                board = chess.Board(fen)
                self.assertTrue(board.is_valid(), fen)
                self.assertEqual(board.fen(en_passant="legal"), fen)
                self.assertEqual(zobrist_key(board), int(key))
                move = chess.Move.from_uci(uci)
                self.assertIn(move, board.legal_moves, fen)
                self.assertEqual(int(ply), 2 * (board.fullmove_number - 1) + (not board.turn))
                if int(index) > 0:
                    after = previous[0].copy()
                    after.push(previous[1])
                    self.assertEqual(after.fen(en_passant="legal"), fen)
                    self.assertEqual(int(result), -previous[2])
                else:
                    stems += 1
                previous = (board, move, int(result))
            self.assertGreater(stems, 100)

            output = Path(directory) / "packed"
            manifest = import_binpack(FIXTURE, output, converter=CONVERTER, sample_rate=0.5,
                                      seed=1, max_positions=50000)
            data = PackedDataset(output)
            self.assertEqual(data.manifest["records"]["total"], 50000)
            result = np.asarray(data.arrays["result"])
            self.assertTrue(set(np.unique(result).tolist()) <= {-1, 0, 1})
            target = np.asarray(data.arrays["target"])
            self.assertTrue(np.all(np.abs(target) <= 1.0))
            summary = manifest["binpack_provenance"]["converter_summary"]
            self.assertTrue(summary["stopped_at_max_positions"])
            self.assertGreater(summary["dropped"]["unsampled"], 0)
            print(json.dumps(manifest["binpack_provenance"]["label_stats"]))


if __name__ == "__main__":
    unittest.main()
