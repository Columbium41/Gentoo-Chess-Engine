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
DEFAULT_ACTIVATION_TIMEOUT = 10.0


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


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

    identity: str | None = None
    build_type: str | None = None
    active_network: Path | None = None
    classical = False
    for line in result["lines"].splitlines():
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
        status, evaluator = "confirmed", "nnue"
    elif active_network is not None:
        raise RuntimeError(f"engine has NNUE active when classical was requested: {active_network}")
    elif classical:
        status, evaluator = "confirmed", "classical"
    else:
        status, evaluator = "legacy/unconfirmed-classical", "classical"

    return {
        "status": status,
        "evaluator": evaluator,
        "network_path": str(active_network) if active_network else None,
        "network_sha256": requested_hash,
        "build_type": build_type,
        "build_identity": identity,
    }


__all__ = ["verify_engine_activation"]
