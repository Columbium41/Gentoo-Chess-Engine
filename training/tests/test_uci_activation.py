from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import chess.engine

from training.uci_activation import DEFAULT_ACTIVATION_TIMEOUT, verify_engine_activation


class UciActivationTests(unittest.TestCase):
    def test_default_timeout_is_bounded_and_rejects_nonpositive_or_nonfinite_values(self):
        self.assertTrue(0 < DEFAULT_ACTIVATION_TIMEOUT < float("inf"))
        for timeout in (0, -1, float("inf"), float("nan"), None):
            with self.subTest(timeout=timeout), self.assertRaisesRegex(ValueError, "finite and positive"):
                verify_engine_activation(object(), None, timeout=timeout)

    def test_confirms_evaluator_from_the_running_process(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            engine_path = root / "fake_uci.py"
            network = root / "candidate.nnue"
            network.write_bytes(b"fake network")
            engine_path.write_text(
                "#!/usr/bin/env python3\n"
                "import sys\n"
                "for line in sys.stdin:\n"
                " line=line.strip()\n"
                " if line=='uci': print('uciok', flush=True)\n"
                " elif line=='isready':\n"
                f"  print('info string build type Release identity {'b' * 64}', flush=True)\n"
                f"  print('info string evaluator nnue file {network}', flush=True)\n"
                "  print('readyok', flush=True)\n"
                " elif line=='quit': break\n",
                encoding="utf-8",
            )
            engine_path.chmod(0o755)
            engine = chess.engine.SimpleEngine.popen_uci(str(engine_path))
            try:
                result = verify_engine_activation(engine, network, timeout=2)
                self.assertEqual(result["status"], "confirmed")
                self.assertEqual(result["evaluator"], "nnue")
                self.assertEqual(result["network_path"], str(network.resolve()))
                self.assertEqual(result["build_identity"], "b" * 64)
                with self.assertRaisesRegex(RuntimeError, "NNUE active"):
                    verify_engine_activation(engine, None, timeout=2)
            finally:
                engine.quit()


if __name__ == "__main__":
    unittest.main()
