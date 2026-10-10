"""Confirm the evaluator selected by an already-running UCI engine."""

from __future__ import annotations

import asyncio
import hashlib
import math
import re
from pathlib import Path
from typing import Any


_IDENTITY = re.compile(r"^info string build type (\S+) identity ([0-9a-fA-F]{64})$")
_NNUE = re.compile(r"^info string evaluator nnue file (.+)$")
_FALLBACK = re.compile(r"^info string evaluator classical_fallback file (.+)$")
# Machine-readable runtime evaluator status (S30-07). The engine emits it on
# every ``isready`` and, once an NNUE session has failed, before each
# ``bestmove`` and ``eval`` result. ``classical_fallback`` or a nonzero
# ``fallback_evals`` means classical scores were served for a requested NNUE.
EVALUATOR_STATUS = re.compile(
    r"^info string evaluator_status backend (nnue|classical|classical_fallback) "
    r"fallback_evals (\d+)$")
DEFAULT_ACTIVATION_TIMEOUT = 10.0


class EvaluatorFallbackError(RuntimeError):
    """The engine replaced requested NNUE evaluation with classical fallback."""


def classical_option(engine: Any) -> dict[str, str]:
    """Options that select classical evaluation on ``engine``.

    The engine may load a default network at startup, so classical must be
    requested with an empty ``NNUEFile``. Engines without that option, such as
    a Stockfish teacher, need nothing.
    """
    try:
        return {"NNUEFile": ""} if "NNUEFile" in engine.options else {}
    except (AttributeError, TypeError):
        return {}


def parse_evaluator_status(line: str) -> dict[str, object] | None:
    """Parse one ``info string evaluator_status`` record, or return None."""
    match = EVALUATOR_STATUS.fullmatch(line.strip())
    if not match:
        return None
    return {"backend": match.group(1), "fallback_evals": int(match.group(2))}


def is_fallback_record(line: str) -> bool:
    """True for any engine line reporting an NNUE runtime fallback."""
    text = line.strip()
    status = parse_evaluator_status(text)
    if status is not None:
        return status["backend"] == "classical_fallback" or status["fallback_evals"] > 0
    return _FALLBACK.fullmatch(text) is not None or text.endswith(
        " contract classical-fallback-v1")


def require_no_fallback(lines) -> None:
    """Raise EvaluatorFallbackError if any line reports runtime fallback."""
    for line in lines:
        if is_fallback_record(line):
            raise EvaluatorFallbackError(f"engine reported NNUE runtime fallback: {line.strip()}")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _isready_lines(engine: Any, timeout: float) -> list[str]:
    """Send ``isready`` to *engine* and return every line up to ``readyok``."""
    try:
        import chess.engine
    except ImportError as error:  # pragma: no cover - dependency setup
        raise RuntimeError("activation checks require python-chess") from error
    protocol = engine.protocol
    captured: list[str] = []

    class ReadyCommand(chess.engine.BaseCommand[dict[str, str]]):
        def start(self) -> None:
            self._engine.send_line("isready")

        def line_received(self, line: str) -> None:
            captured.append(line)
            if line == "readyok":
                self.result.set_result({"lines": "\n".join(captured)})
                self.set_finished()

    factory = lambda proto: ReadyCommand(proto)
    future = asyncio.run_coroutine_threadsafe(protocol.communicate(factory), protocol.loop)
    try:
        result = future.result(timeout=timeout)
    except TimeoutError as error:
        future.cancel()
        raise TimeoutError("timed out confirming active UCI evaluator") from error
    return result["lines"].splitlines()


def check_info_for_fallback(info: Any) -> None:
    """Raise EvaluatorFallbackError if a search ``info`` dict carries a fallback record."""
    text = info.get("string") if isinstance(info, dict) else None
    if isinstance(text, str):
        require_no_fallback([f"info string {text}"])


def verify_no_runtime_fallback(engine: Any, *, timeout: float = DEFAULT_ACTIVATION_TIMEOUT) -> dict[str, object]:
    """Re-run ``isready`` and require the live process still serves real NNUE.

    Raises EvaluatorFallbackError on fallback records, a non-NNUE backend, a
    nonzero fallback count, or a missing status record (legacy engine).
    """
    lines = _isready_lines(engine, timeout)
    require_no_fallback(lines)
    status = None
    for line in lines:
        parsed = parse_evaluator_status(line)
        if parsed is not None:
            status = parsed
    if status is None or status["backend"] != "nnue" or status["fallback_evals"] != 0:
        raise EvaluatorFallbackError(
            f"post-run evaluator status is not healthy NNUE: {status}")
    return status


def verify_engine_activation(
    engine: Any, network_path: Path | None, *, timeout: float = DEFAULT_ACTIVATION_TIMEOUT
) -> dict[str, object]:
    """Issue ``isready`` to *engine* and validate its active evaluator report.

    ``engine`` is a running ``chess.engine.SimpleEngine``. This deliberately
    interrogates the same process that will perform the run.
    """
    try:
        import chess.engine
    except ImportError as error:  # pragma: no cover - dependency setup
        raise RuntimeError("activation checks require python-chess") from error
    if not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("activation timeout must be finite and positive")

    requested = Path(network_path).expanduser().resolve() if network_path else None
    if requested is not None:
        requested_hash = _sha256(requested)
    else:
        requested_hash = None
    lines = _isready_lines(engine, timeout)

    identity: str | None = None
    build_type: str | None = None
    active_network: Path | None = None
    classical = False
    status: dict[str, object] | None = None
    require_no_fallback(lines)
    for line in lines:
        parsed = parse_evaluator_status(line)
        if parsed is not None:
            status = parsed
        match = _IDENTITY.fullmatch(line)
        if match:
            build_type, identity = match.group(1), match.group(2).lower()
        match = _NNUE.fullmatch(line)
        if match:
            active_network = Path(match.group(1)).expanduser().resolve()
        elif line == "info string evaluator classical":
            classical = True

    if requested is not None:
        if active_network != requested:
            raise RuntimeError(
                f"requested NNUE {requested} is not active (engine reports {active_network})"
            )
        if not build_type or not identity:
            raise RuntimeError("engine confirmed NNUE but omitted its build type or build identity")
        # Engines without runtime status cannot prove the NNUE actually ran.
        if status is None or status["backend"] != "nnue":
            raise RuntimeError(
                "engine confirmed NNUE but did not report evaluator_status backend nnue")
        outcome, evaluator = "confirmed", "nnue"
    elif active_network is not None:
        raise RuntimeError(f"engine has NNUE active when classical was requested: {active_network}")
    elif status is not None and status["backend"] != "classical":
        raise RuntimeError(f"engine reports backend {status['backend']} when classical was requested")
    elif classical:
        outcome, evaluator = "confirmed", "classical"
    else:
        outcome, evaluator = "legacy/unconfirmed-classical", "classical"

    return {
        "status": outcome,
        "evaluator": evaluator,
        "backend": status["backend"] if status else None,
        "fallback_evals": status["fallback_evals"] if status else None,
        "network_path": str(active_network) if active_network else None,
        "network_sha256": requested_hash,
        "build_type": build_type,
        "build_identity": identity,
    }


__all__ = [
    "EVALUATOR_STATUS",
    "EvaluatorFallbackError",
    "check_info_for_fallback",
    "is_fallback_record",
    "parse_evaluator_status",
    "require_no_fallback",
    "verify_engine_activation",
    "verify_no_runtime_fallback",
]
