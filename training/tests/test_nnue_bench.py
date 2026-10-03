from __future__ import annotations

import tempfile
import unittest
from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path

from training.nnue.bench import (
    PositionRecord, UciProcess, _activation, _result_checks, parse_positions,
)


class BenchSuiteTests(unittest.TestCase):
    def test_repository_tactical_epd_parses_as_four_field_epd(self):
        path = Path("tests/search/tactical_positions.epd")
        positions = parse_positions(path)
        self.assertEqual(len(positions), 4)
        self.assertEqual(positions[0].fen.split()[-2:], ["0", "1"])
        self.assertEqual(positions[0].identifier, "capture the hanging queen")
        self.assertEqual(positions[0].expected, ("d1d8",))
        self.assertEqual(positions[0].depth, 4)

    def test_valid_six_field_fen_preserves_clocks_and_operations(self):
        with tempfile.TemporaryDirectory() as temporary:
            suite = Path(temporary) / "positions.epd"
            suite.write_text(
                "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 7 12; "
                'id "clocked start"; bm e2e4; depth 2;\n', encoding="utf-8"
            )
            position = parse_positions(suite)[0]
            self.assertEqual(position.fen.split()[-2:], ["7", "12"])
            self.assertEqual(position.identifier, "clocked start")
            self.assertEqual(position.expected, ("e2e4",))
            self.assertEqual(position.depth, 2)

    def test_malformed_clocks_and_invalid_board_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            suite = Path(temporary) / "bad.epd"
            suite.write_text("8/8/8/8/8/8/8/K6k w - - nope 1; depth 1;\n")
            with self.assertRaisesRegex(ValueError, "clock"):
                parse_positions(suite)
            suite.write_text("8/8/8/8/8/8/8/8 w - -; depth 1;\n")
            with self.assertRaisesRegex(ValueError, "invalid board"):
                parse_positions(suite)


class BoundedProcessTests(unittest.TestCase):
    def test_partial_output_obeys_deadline_and_close_reaps_process(self):
        with tempfile.TemporaryDirectory() as temporary:
            engine = Path(temporary) / "silent.py"
            engine.write_text("#!/usr/bin/env python3\nimport sys,time\nsys.stdout.write('uci'); sys.stdout.flush(); time.sleep(2)\n")
            engine.chmod(0o755)
            with tempfile.TemporaryFile(mode="w+b") as stderr:
                client = UciProcess(engine, stderr)
                try:
                    with self.assertRaises(TimeoutError):
                        client.until(lambda line: line == "uciok", 0.05)
                finally:
                    client.close()
                self.assertIsNotNone(client.process.poll())

    def test_crash_is_reported_and_child_reaped(self):
        with tempfile.TemporaryDirectory() as temporary:
            engine = Path(temporary) / "crash.py"
            engine.write_text("#!/usr/bin/env python3\nraise SystemExit(7)\n")
            engine.chmod(0o755)
            with tempfile.TemporaryFile(mode="w+b") as stderr:
                client = UciProcess(engine, stderr)
                try:
                    with self.assertRaises(RuntimeError):
                        client.until(lambda line: line == "uciok", 1)
                finally:
                    diagnostics = client.close()
                self.assertEqual(client.process.returncode, 7)

    def test_missing_incomplete_illegal_and_wrong_bestmove_are_rejected(self):
        record = PositionRecord(
            "3q3k/8/8/8/8/8/8/3RK3 w - - 0 1", "queen", 4, ("d1d8",), 1
        )
        self.assertEqual(_result_checks(record, 0, 0, "d1d8"), (False, True, True))
        self.assertEqual(_result_checks(record, 3, 99, "d1d8"), (False, True, True))
        self.assertEqual(_result_checks(record, 4, 99, "d1d7"), (True, True, False))
        self.assertEqual(_result_checks(record, 4, 99, "e1e8"), (True, False, False))
        self.assertEqual(_result_checks(record, 4, 99, "d1d8"), (True, True, True))

    def test_activation_requires_exact_network_and_build_report(self):
        from training.nnue.bench import _activation
        import tempfile
        with tempfile.TemporaryDirectory() as temporary:
            network = Path(temporary) / "candidate.nnue"
            network.write_bytes(b"network")
            status = [
                "info string build type Release identity " + "a" * 64,
                f"info string evaluator nnue file {network}",
            ]
            with self.assertRaisesRegex(RuntimeError, "backend nnue"):
                _activation(status, network)
            status.append("info string evaluator_status backend nnue fallback_evals 0")
            self.assertEqual(_activation(status, network)["build_type"], "Release")
            with self.assertRaisesRegex(RuntimeError, "not active"):
                _activation([status[0], status[2]], network)
            with self.assertRaisesRegex(RuntimeError, "build identity"):
                _activation(status[1:], network)
            from training.uci_activation import EvaluatorFallbackError
            with self.assertRaises(EvaluatorFallbackError):
                _activation([*status, "info string evaluator_status backend classical_fallback fallback_evals 2"], network)

    def _fake_engine(self, mode):
        """mode: healthy | mid (record during 2nd search) | silent (only isready shows it)."""
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / f"engine-{mode}.py"
        path.write_text(
            "#!/usr/bin/env python3\nimport sys\n"
            f"mode = {mode!r}\nsearches = 0\n"
            "for raw in sys.stdin:\n"
            "    c = raw.strip()\n"
            "    if c == 'isready':\n"
            "        bad = mode != 'healthy' and searches >= 2\n"
            "        print('info string evaluator_status backend ' + ('classical_fallback' if bad else 'nnue') + ' fallback_evals ' + ('3' if bad else '0'), flush=True)\n"
            "        print('readyok', flush=True)\n"
            "    elif c.startswith('go '):\n"
            "        searches += 1\n"
            "        if mode == 'mid' and searches == 2:\n"
            "            print('info string evaluator_status backend classical_fallback fallback_evals 1', flush=True)\n"
            "        print('info depth 2 nodes 10', flush=True)\n"
            "        print('bestmove e2e4', flush=True)\n"
            "    elif c == 'quit':\n"
            "        break\n")
        path.chmod(0o755)
        return path

    def _search_twice_then_verify(self, mode):
        from training.nnue.bench import _search, _verify_runtime_backend
        record = PositionRecord("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", "start", 2, (), 1)
        with tempfile.TemporaryFile(mode="w+b") as stderr:
            client = UciProcess(self._fake_engine(mode), stderr)
            try:
                _search(client, record)
                _search(client, record)
                _verify_runtime_backend(client)
            finally:
                client.close()

    def test_healthy_nnue_run_passes_runtime_checks(self):
        self._search_twice_then_verify("healthy")

    def test_fallback_record_during_search_is_rejected(self):
        from training.uci_activation import EvaluatorFallbackError
        with self.assertRaises(EvaluatorFallbackError):
            self._search_twice_then_verify("mid")

    def test_fallback_visible_only_post_run_is_rejected(self):
        from training.uci_activation import EvaluatorFallbackError
        with self.assertRaises(EvaluatorFallbackError):
            self._search_twice_then_verify("silent")

    def test_benchmark_cli_rejects_unbounded_timeouts(self):
        from training.nnue.bench import main
        for flag, value in (("--handshake-timeout", "nan"), ("--search-timeout", "inf"),
                            ("--search-timeout", "0"), ("--handshake-timeout", "-1")):
            with self.subTest(flag=flag, value=value), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                main([flag, value])


class BenchProvenanceCollisionTests(unittest.TestCase):
    def _run_with_output(self, root, output):
        import argparse
        import json
        from unittest.mock import patch
        from training.nnue import bench
        sentinel, dataset = root / "checkpoint.pt", root / "dataset.json"
        sentinel.write_bytes(b"checkpoint bytes")
        dataset.write_text(json.dumps({"inputs": {"labeled_positions": {
            "path": "labels.jsonl", "sha256": "0" * 64}}}))
        (root / "labels.jsonl").write_bytes(b"labels")
        manifest = root / "network.manifest.json"
        manifest.write_text(json.dumps({
            "checkpoint": {"path": str(sentinel), "sha256": "0" * 64},
            "dataset_manifest": {"path": str(dataset), "sha256": "0" * 64}}))
        args = argparse.Namespace(engine="", network="", positions="", output=str(output),
                                  transition_test="", manifest=str(manifest), seed=0)
        written = []
        stderr = StringIO()
        with patch.object(bench, "_write", lambda path, rows: written.append(path)), \
                redirect_stderr(stderr):
            self.exit_code = bench.run(args, invocation=("bench",))
        self.stderr_text = stderr.getvalue()
        return written

    def test_report_cannot_target_transitive_manifest_inputs(self):
        for name in ("checkpoint.pt", "labels.jsonl", "dataset.json",
                     "./checkpoint.pt", "link.tsv"):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                (root / "labels.jsonl").write_bytes(b"labels")
                if name == "link.tsv":
                    (root / "link.tsv").symlink_to(root / "checkpoint.pt")
                written = self._run_with_output(root, root / name)
                protected = {(root / item).resolve() for item in
                             ("checkpoint.pt", "labels.jsonl", "dataset.json")}
                # Rejected outright: no silent redirect to build/nnue-bench-results.tsv.
                self.assertEqual(written, [])
                self.assertEqual(self.exit_code, 1)
                self.assertIn("REJECTED", self.stderr_text)
                for path in written:
                    self.assertNotIn(Path(path).resolve(), protected)
                self.assertEqual((root / "checkpoint.pt").read_bytes(), b"checkpoint bytes")
                self.assertEqual((root / "labels.jsonl").read_bytes(), b"labels")

    def test_distinct_report_output_is_written(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            written = self._run_with_output(root, root / "report.tsv")
            self.assertEqual([Path(path).resolve() for path in written], [(root / "report.tsv").resolve()])


if __name__ == "__main__":
    unittest.main()
