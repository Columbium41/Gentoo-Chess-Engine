from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import chess.engine

from training.uci_activation import (
    DEFAULT_ACTIVATION_TIMEOUT,
    EvaluatorFallbackError,
    classical_option,
    is_fallback_record,
    parse_evaluator_status,
    require_no_fallback,
    verify_engine_activation,
)


def _fake_engine(root: Path, network: Path, *, status: bool = True) -> Path:
    """Fake UCI engine whose NNUE session fails over to classical after ``go``."""
    engine_path = root / "fake_uci.py"
    status_line = (
        "  print('info string evaluator_status backend ' + backend + ' fallback_evals ' + str(evals), flush=True)\n"
        if status else ""
    )
    engine_path.write_text(
        "#!/usr/bin/env python3\n"
        "import sys\n"
        "failed=False\n"
        "for line in sys.stdin:\n"
        " line=line.strip()\n"
        " backend='classical_fallback' if failed else 'nnue'\n"
        " evals=3 if failed else 0\n"
        " if line=='uci': print('uciok', flush=True)\n"
        " elif line=='isready':\n"
        f"  print('info string build type Release identity {'b' * 64}', flush=True)\n"
        + status_line +
        "  if failed:\n"
        f"   print('info string evaluator classical_fallback file {network}', flush=True)\n"
        "  else:\n"
        f"   print('info string evaluator nnue file {network}', flush=True)\n"
        "  print('readyok', flush=True)\n"
        " elif line.startswith('go'):\n"
        "  failed=True\n"
        "  print('info string evaluator_status backend classical_fallback fallback_evals 3', flush=True)\n"
        "  print('bestmove e2e4', flush=True)\n"
        " elif line=='quit': break\n",
        encoding="utf-8",
    )
    engine_path.chmod(0o755)
    return engine_path


class UciActivationTests(unittest.TestCase):
    def test_classical_option_clears_nnue_only_when_the_engine_declares_it(self):
        class Engine:
            def __init__(self, options):
                self.options = options

        self.assertEqual(classical_option(Engine({"NNUEFile": None})), {"NNUEFile": ""})
        self.assertEqual(classical_option(Engine({"EvalFile": None})), {})
        self.assertEqual(classical_option(object()), {})

    def test_default_timeout_is_bounded_and_rejects_nonpositive_or_nonfinite_values(self):
        self.assertTrue(0 < DEFAULT_ACTIVATION_TIMEOUT < float("inf"))
        for timeout in (0, -1, float("inf"), float("nan"), None):
            with self.subTest(timeout=timeout), self.assertRaisesRegex(ValueError, "finite and positive"):
                verify_engine_activation(object(), None, timeout=timeout)

    def test_confirms_evaluator_from_the_running_process(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            network = root / "candidate.nnue"
            network.write_bytes(b"fake network")
            engine = chess.engine.SimpleEngine.popen_uci(str(_fake_engine(root, network)))
            try:
                result = verify_engine_activation(engine, network, timeout=2)
                self.assertEqual(result["status"], "confirmed")
                self.assertEqual(result["evaluator"], "nnue")
                self.assertEqual(result["backend"], "nnue")
                self.assertEqual(result["fallback_evals"], 0)
                self.assertEqual(result["network_path"], str(network.resolve()))
                self.assertEqual(result["build_identity"], "b" * 64)
                with self.assertRaisesRegex(RuntimeError, "NNUE active"):
                    verify_engine_activation(engine, None, timeout=2)
            finally:
                engine.quit()

    def test_rejects_runtime_fallback_after_search(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            network = root / "candidate.nnue"
            network.write_bytes(b"fake network")
            engine = chess.engine.SimpleEngine.popen_uci(str(_fake_engine(root, network)))
            try:
                self.assertEqual(verify_engine_activation(engine, network, timeout=2)["backend"], "nnue")
                result = engine.play(chess.Board(), chess.engine.Limit(depth=1),
                                     info=chess.engine.INFO_ALL)
                self.assertTrue(is_fallback_record("info string " + result.info["string"]))
                with self.assertRaises(EvaluatorFallbackError):
                    verify_engine_activation(engine, network, timeout=2)
                # Fallback is never mistaken for a classical request either.
                with self.assertRaises(EvaluatorFallbackError):
                    verify_engine_activation(engine, None, timeout=2)
            finally:
                engine.quit()

    def test_requested_nnue_requires_runtime_status_support(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            network = root / "candidate.nnue"
            network.write_bytes(b"fake network")
            engine = chess.engine.SimpleEngine.popen_uci(
                str(_fake_engine(root, network, status=False)))
            try:
                with self.assertRaisesRegex(RuntimeError, "evaluator_status"):
                    verify_engine_activation(engine, network, timeout=2)
            finally:
                engine.quit()

    def test_parses_status_and_fallback_records(self):
        self.assertEqual(
            parse_evaluator_status("info string evaluator_status backend nnue fallback_evals 0"),
            {"backend": "nnue", "fallback_evals": 0})
        self.assertIsNone(parse_evaluator_status("info string evaluator nnue file /x"))
        for line in (
            "info string evaluator_status backend classical_fallback fallback_evals 1",
            "info string evaluator_status backend nnue fallback_evals 2",
            "info string evaluator classical_fallback file /tmp/a b.nnue",
            "info string eval raw_score 15 units classical_centipawns contract classical-fallback-v1",
        ):
            with self.subTest(line=line):
                self.assertTrue(is_fallback_record(line))
                with self.assertRaises(EvaluatorFallbackError):
                    require_no_fallback(["readyok", line])
        for line in (
            "info string evaluator_status backend nnue fallback_evals 0",
            "info string evaluator_status backend classical fallback_evals 0",
            "info string evaluator classical",
            "info string evaluator nnue file /tmp/candidate.nnue",
            "info string eval raw_score 37 units integer_runtime_score contract nnue-v1",
        ):
            with self.subTest(line=line):
                self.assertFalse(is_fallback_record(line))
        require_no_fallback(["readyok"])


    def test_info_dict_and_post_run_helpers(self):
        from unittest import mock
        from training.uci_activation import check_info_for_fallback, verify_no_runtime_fallback
        check_info_for_fallback({"string": "evaluator nnue file x"})
        check_info_for_fallback({})
        with self.assertRaises(EvaluatorFallbackError):
            check_info_for_fallback({"string": "evaluator_status backend classical_fallback fallback_evals 1"})
        target = "training.uci_activation._isready_lines"
        with mock.patch(target, return_value=["info string evaluator_status backend nnue fallback_evals 0", "readyok"]):
            self.assertEqual(verify_no_runtime_fallback(object())["backend"], "nnue")
        for lines in (["readyok"],
                      ["info string evaluator_status backend classical fallback_evals 0", "readyok"],
                      ["info string evaluator_status backend nnue fallback_evals 2", "readyok"]):
            with mock.patch(target, return_value=lines), self.assertRaises(EvaluatorFallbackError):
                verify_no_runtime_fallback(object())


if __name__ == "__main__":
    unittest.main()
