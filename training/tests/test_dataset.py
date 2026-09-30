import struct
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import chess

from training.nnue.dataset import (
    DATASET_HEADER_SIZE,
    DATASET_MAGIC,
    DATASET_RECORD_SIZE,
    DATASET_VERSION,
    PositionRecord,
    read_dataset,
    write_dataset,
)
from training.nnue.manifest import _castling_rights, _piece_bytes
from training.nnue.sample_positions import zobrist_key


HEADER = struct.Struct("<4sHHIQ")
RECORD = struct.Struct("<Q64sBBbIfB")
FEATURE_LAYOUT_ID = 1


def sample_record(zobrist: int = 1) -> PositionRecord:
    board = chess.Board()
    if zobrist == 2:
        board.push_uci("e2e4")
    zobrist = zobrist_key(board)
    return PositionRecord(
        zobrist=zobrist,
        board=_piece_bytes(board),
        side_to_move=int(board.turn),
        castling_rights=_castling_rights(board),
        en_passant_square=board.ep_square if board.ep_square is not None else -1,
        ply=12,
        target=0.25,
        source=2,
    )


def write_header(
    path: Path,
    *,
    version: int = DATASET_VERSION,
    feature_layout_id: int = FEATURE_LAYOUT_ID,
    record_size: int = DATASET_RECORD_SIZE,
    record_count: int = 0,
) -> None:
    path.write_bytes(
        HEADER.pack(
            DATASET_MAGIC,
            version,
            feature_layout_id,
            record_size,
            record_count,
        )
    )


class DatasetTest(unittest.TestCase):
    def test_write_and_read_round_trip_uses_fixed_sizes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "positions.nnd"
            records = [sample_record(1), sample_record(2)]

            count = write_dataset(path, records)
            loaded = list(read_dataset(path))

            self.assertEqual(count, len(records))
            self.assertEqual(loaded, records)
            self.assertEqual(path.read_bytes()[:4], DATASET_MAGIC)
            magic, version, layout, record_size, record_count = HEADER.unpack(
                path.read_bytes()[:DATASET_HEADER_SIZE]
            )
            self.assertEqual(magic, DATASET_MAGIC)
            self.assertEqual(version, DATASET_VERSION)
            self.assertEqual(layout, FEATURE_LAYOUT_ID)
            self.assertEqual(record_size, DATASET_RECORD_SIZE)
            self.assertEqual(record_count, len(records))
            self.assertEqual(
                path.stat().st_size,
                DATASET_HEADER_SIZE + len(records) * DATASET_RECORD_SIZE,
            )

    def test_read_dataset_returns_a_stream(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "positions.nnd"
            write_dataset(path, [sample_record()])

            iterator = read_dataset(path)

            self.assertTrue(hasattr(iterator, "__next__"))
            self.assertEqual(next(iterator), sample_record())
            with self.assertRaises(StopIteration):
                next(iterator)

    def test_rejects_truncated_headers_records_counts_and_trailing_data(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            truncated_header = root / "truncated-header.nnd"
            truncated_header.write_bytes(b"NND1")
            with self.assertRaisesRegex(ValueError, "header"):
                list(read_dataset(truncated_header))

            truncated_record = root / "truncated-record.nnd"
            write_header(truncated_record, record_count=1)
            with truncated_record.open("ab") as output:
                output.write(b"\x00" * (RECORD.size - 1))
            with self.assertRaisesRegex(ValueError, "record"):
                list(read_dataset(truncated_record))

            count_mismatch = root / "count-mismatch.nnd"
            write_header(count_mismatch, record_count=2)
            with count_mismatch.open("ab") as output:
                output.write(RECORD.pack(
                    sample_record().zobrist,
                    sample_record().board,
                    sample_record().side_to_move,
                    sample_record().castling_rights,
                    sample_record().en_passant_square,
                    sample_record().ply,
                    sample_record().target,
                    sample_record().source,
                ))
            with self.assertRaisesRegex(ValueError, "record"):
                list(read_dataset(count_mismatch))

            trailing_data = root / "trailing-data.nnd"
            write_dataset(trailing_data, [sample_record()])
            with trailing_data.open("ab") as output:
                output.write(b"x")
            with self.assertRaisesRegex(ValueError, "trailing"):
                list(read_dataset(trailing_data))

    def test_rejects_incompatible_headers(self):
        cases = (
            ("version", {"version": DATASET_VERSION + 1}, "version"),
            ("layout", {"feature_layout_id": FEATURE_LAYOUT_ID + 1}, "layout"),
            ("record-size", {"record_size": DATASET_RECORD_SIZE + 1}, "size"),
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name, fields, message in cases:
                with self.subTest(name=name):
                    path = root / f"{name}.nnd"
                    write_header(path, **fields)
                    with self.assertRaisesRegex(ValueError, message):
                        list(read_dataset(path))

    def test_rejects_duplicate_zobrist_keys_on_write_and_read(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "duplicate-write.nnd"
            with self.assertRaisesRegex(ValueError, "duplicate"):
                write_dataset(path, [sample_record(7), sample_record(7)])

            path = root / "duplicate-read.nnd"
            first = sample_record()
            write_header(path, record_count=2)
            with path.open("ab") as output:
                for record in (first, first):
                    output.write(
                        RECORD.pack(
                            record.zobrist,
                            record.board,
                            record.side_to_move,
                            record.castling_rights,
                            record.en_passant_square,
                            record.ply,
                            record.target,
                            record.source,
                        )
                    )
            with self.assertRaisesRegex(ValueError, "duplicate"):
                list(read_dataset(path))

    def test_rejects_invalid_record_fields(self):
        invalid_records = (
            ("board", b"\x00" * 63),
            ("zobrist", 1 << 64),
            ("zobrist-type", 1.5),
            ("side_to_move", 2),
            ("castling_rights", 16),
            ("en_passant_square", -2),
            ("ply", 1 << 32),
            ("target-high", 1.01),
            ("target-low", -1.01),
            ("target-nan", float("nan")),
            ("target-infinity", float("inf")),
            ("source", 256),
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.nnd"
            for name, value in invalid_records:
                with self.subTest(name=name):
                    record = replace(sample_record(), **{name.split("-")[0]: value})
                    with self.assertRaises(ValueError):
                        write_dataset(path, [record])

    def test_write_and_read_reject_invalid_board_codes_kings_and_zobrist(self):
        valid = sample_record()
        invalids = (
            replace(valid, board=bytes([255]) + valid.board[1:]),
            replace(valid, board=bytes(64)),
            replace(valid, zobrist=valid.zobrist ^ 1),
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for index, record in enumerate(invalids):
                with self.subTest(index=index):
                    with self.assertRaises(ValueError):
                        write_dataset(root / "bad.nnd", [record])

                    path = root / "bad-read.nnd"
                    write_header(path, record_count=1)
                    path.write_bytes(path.read_bytes() + RECORD.pack(
                        record.zobrist, record.board, record.side_to_move,
                        record.castling_rights, record.en_passant_square,
                        record.ply, record.target, record.source,
                    ))
                    with self.assertRaises(ValueError):
                        list(read_dataset(path))

    def test_special_and_terminal_positions_round_trip(self):
        boards = [
            chess.Board(),
            chess.Board("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1"),
            chess.Board("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 2"),
            chess.Board("k7/6P1/8/8/8/8/8/4K3 w - - 0 1"),
            chess.Board("7k/6Q1/6K1/8/8/8/8/8 b - - 0 1"),
        ]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "special.nnd"
            records = [PositionRecord(
                zobrist=zobrist_key(board), board=_piece_bytes(board),
                side_to_move=int(board.turn),
                castling_rights=_castling_rights(board),
                en_passant_square=board.ep_square if board.ep_square is not None else -1,
                ply=0, target=0.0, source=1,
            ) for board in boards]
            write_dataset(path, records)
            self.assertEqual(list(read_dataset(path)), records)


if __name__ == "__main__":
    unittest.main()
