import struct
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from training.nnue.dataset import (
    DATASET_HEADER_SIZE,
    DATASET_MAGIC,
    DATASET_RECORD_SIZE,
    DATASET_VERSION,
    PositionRecord,
    read_dataset,
    write_dataset,
)


HEADER = struct.Struct("<4sHHIQ")
RECORD = struct.Struct("<Q64sBBbIfB")
FEATURE_LAYOUT_ID = 1


def sample_record(zobrist: int = 1) -> PositionRecord:
    return PositionRecord(
        zobrist=zobrist,
        board=bytes(range(64)),
        side_to_move=1,
        castling_rights=0b1111,
        en_passant_square=-1,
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
            first = sample_record(7)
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


if __name__ == "__main__":
    unittest.main()
