import struct
import tempfile
import unittest
import zlib
from pathlib import Path
from unittest import mock

from training.nnue import network_manifest
from training.nnue.format import (
    FEATURE_COUNT,
    HEADER_SIZE,
    read_header,
    read_weight_file,
    validate_runtime_load,
    write_weight_file,
)

ACC, HID = 4, 2


def fixture_values(output_weight=0.0):
    return {
        "white_bias": [0.0] * ACC,
        "black_bias": [0.0] * ACC,
        "white_transformer": [0.0] * (FEATURE_COUNT * ACC),
        "black_transformer": [0.0] * (FEATURE_COUNT * ACC),
        "linear1": [0.0] * (HID * ACC * 2),
        "linear1_bias": [0.0] * HID,
        "linear2": [0.0] * (HID * HID),
        "linear2_bias": [0.0] * HID,
        "output": [output_weight] * HID,
        "output_bias": 0.0,
    }


class WeightFormatTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)

    def write(self, name="net.nnue", **kwargs):
        path = self.dir / name
        write_weight_file(
            path, fixture_values(kwargs.pop("output_weight", 0.0)),
            feature_count=FEATURE_COUNT, accumulator_size=ACC, hidden_size=HID,
            transformer_scale=1.0, dense_scale=1.0, output_scale=1.0,
        )
        return path

    def test_valid_file_decodes_with_float32_semantics(self):
        path = self.write(output_weight=2.0)
        header, values = read_weight_file(path)
        self.assertEqual(header.accumulator_size, ACC)
        self.assertEqual(values["output"], [2.0, 2.0])
        self.assertEqual(read_header(path), header)

    def test_float32_overflow_is_rejected_like_cpp(self):
        # Dense scale ~3e38 with int16 output weights of 2 overflows float32
        # (a finite value in double precision), which the C++ loader rejects.
        path = self.write(output_weight=2.0)
        data = bytearray(path.read_bytes())
        struct.pack_into("<f", data, 32, 3.0e38)
        path.write_bytes(bytes(data))
        read_header(path)  # header + CRC alone cannot see the problem
        with self.assertRaisesRegex(ValueError, "not finite as float32"):
            read_weight_file(path)
        with self.assertRaisesRegex(ValueError, "not finite as float32"):
            validate_runtime_load(path)

    def test_output_bias_overflow_is_rejected(self):
        path = self.write()
        data = bytearray(path.read_bytes())
        struct.pack_into("<f", data, 32, 3.0e38)
        struct.pack_into("<h", data, len(data) - 2, 2)
        struct.pack_into(
            "<I", data, 48, zlib.crc32(bytes(data[HEADER_SIZE:])) & 0xFFFFFFFF
        )
        path.write_bytes(bytes(data))
        with self.assertRaisesRegex(ValueError, "output_bias"):
            read_weight_file(path)

    def test_manifest_verification_checks_runtime_load(self):
        path = self.write()
        with mock.patch.object(
            network_manifest, "validate_runtime_load",
            side_effect=ValueError("NNUE decoded x is not finite as float32"),
        ) as patched, self.assertRaisesRegex(ValueError, "not finite"):
            self._verify_with_hash(path)
        patched.assert_called_once()

    def _verify_with_hash(self, path):
        import hashlib, json
        manifest = self.dir / "net.manifest.json"
        manifest.write_text(json.dumps({
            "manifest_version": 1, "kind": "nnue-candidate",
            "network": {"sha256": hashlib.sha256(path.read_bytes()).hexdigest()},
        }))
        return network_manifest.verify_network_manifest(path, manifest)

    def test_trailing_truncated_and_oversized_files_fail_before_payload_read(self):
        path = self.write()
        data = path.read_bytes()
        cases = {
            "trailing": (data + b"\0", "trailing data"),
            "truncated": (data[:-1], "truncated payload"),
            "header_only": (data[:HEADER_SIZE], "truncated payload"),
            "short_header": (data[:10], "truncated NNUE header"),
        }
        for name, (blob, message) in cases.items():
            with self.subTest(name):
                bad = self.dir / f"{name}.nnue"
                bad.write_bytes(blob)
                with self.assertRaisesRegex(ValueError, message):
                    read_header(bad)
                with self.assertRaisesRegex(ValueError, message):
                    read_weight_file(bad)

    def test_huge_claimed_payload_rejected_without_reading_payload(self):
        path = self.write()
        data = bytearray(path.read_bytes()[:HEADER_SIZE])
        struct.pack_into("<Q", data, 40, 2**63)
        bad = self.dir / "huge.nnue"
        bad.write_bytes(bytes(data))
        with mock.patch.object(Path, "read_bytes", side_effect=AssertionError):
            with self.assertRaisesRegex(ValueError, "does not match dimensions"):
                read_header(bad)


    def test_header_width_bound_is_512(self):
        # Header-only checks: 512/32 passes the v1 width bounds (and then
        # fails only on this fixture's payload size), while wider or deeper
        # headers fail the bounds themselves.
        data = bytearray(self.write().read_bytes()[:HEADER_SIZE])
        for accumulator, hidden, message in (
            (512, 32, "payload size does not match dimensions"),
            (512, 16, "payload size does not match dimensions"),
            (513, 32, "dimensions do not match HalfKP v1"),
            (1024, 32, "dimensions do not match HalfKP v1"),
            (512, 33, "dimensions do not match HalfKP v1"),
        ):
            with self.subTest(accumulator=accumulator, hidden=hidden):
                struct.pack_into("<HH", data, 20, accumulator, hidden)
                bad = self.dir / f"width-{accumulator}-{hidden}.nnue"
                bad.write_bytes(bytes(data))
                with self.assertRaisesRegex(ValueError, message):
                    read_header(bad)

    def test_writer_bounds_follow_the_runtime(self):
        values = fixture_values()
        for accumulator in (513, 1024):
            with self.subTest(accumulator=accumulator):
                with self.assertRaisesRegex(ValueError, "accumulator_size does not match"):
                    write_weight_file(
                        self.dir / "wide.nnue", values, feature_count=FEATURE_COUNT,
                        accumulator_size=accumulator, hidden_size=HID,
                        transformer_scale=1.0, dense_scale=1.0, output_scale=1.0,
                    )
        # 512 passes the width bound and is then checked against the values.
        with self.assertRaisesRegex(ValueError, "white_bias has the wrong size"):
            write_weight_file(
                self.dir / "wide.nnue", values, feature_count=FEATURE_COUNT,
                accumulator_size=512, hidden_size=HID,
                transformer_scale=1.0, dense_scale=1.0, output_scale=1.0,
            )


if __name__ == "__main__":
    unittest.main()
