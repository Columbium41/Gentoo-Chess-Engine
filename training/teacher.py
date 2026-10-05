"""UCI teacher-engine lifecycle and score conversion for NNUE labels."""

from __future__ import annotations

import hashlib
import math
import os
import re
import selectors
import shutil
import subprocess
import time
from dataclasses import dataclass, replace
from pathlib import Path


MATE_SCORE_CP = 30000
TARGET_TEMPERATURE_CP = 400.0
TEACHER_PARSER_VERSION = 2
DEFAULT_TIMEOUT = 10.0

_DEPTH_RE = re.compile(r"\bdepth\s+(\d+)\b")
_SCORE_RE = re.compile(r"\bscore\s+(cp|mate)\s+([+-]?\d+)\b")
_MULTIPV_RE = re.compile(r"\bmultipv\s+(\d+)\b")


def score_contract(target_scale: float) -> dict[str, object]:
    """Describe the normalized teacher target consumed by the runtime."""
    return {
        "perspective": "side_to_move",
        "raw_units": "uci_centipawns",
        "target_units": "normalized_evaluator_units",
        "target_scale": target_scale,
        "formula": "2 / (1 + exp(-score_cp / 400)) - 1",
        "mate_score_cp": MATE_SCORE_CP,
        "uci_cp_conversion": "none",
    }


class TeacherError(RuntimeError):
    """Base class for failures while obtaining a teacher score."""


class TeacherUnavailable(TeacherError):
    """The configured teacher executable could not be started."""


class TeacherProtocolError(TeacherError):
    """The teacher violated the required UCI response contract."""


class TeacherTimeout(TeacherError):
    """The teacher did not answer within the configured timeout."""


@dataclass(frozen=True)
class TeacherScore:
    score_cp: int
    target: float
    depth: int
    kind: str
    value: int
    best_move: str | None = None


def normalise_score(score_cp: int) -> float:
    """Convert a centipawn score to the bounded normalized target."""
    return math.tanh(float(score_cp) / (2.0 * TARGET_TEMPERATURE_CP))


def _validate_timeout(timeout: float) -> float:
    try:
        value = float(timeout)
    except (TypeError, ValueError) as error:
        raise ValueError("timeout must be a finite positive number") from error
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError("timeout must be a finite positive number")
    return value


def _validate_depth(depth: int) -> int:
    if isinstance(depth, bool) or not isinstance(depth, int) or depth < 1:
        raise ValueError("depth must be a positive integer")
    return depth


def _validate_fen(fen: str) -> str:
    if not isinstance(fen, str) or not fen.strip():
        raise ValueError("fen must be a non-empty string")
    if "\r" in fen or "\n" in fen:
        raise ValueError("fen must not contain newlines")
    return fen.strip()


class UciTeacher:
    """Run one UCI teacher process and reuse it for multiple positions."""

    def __init__(self, engine_path: str | Path, timeout: float = DEFAULT_TIMEOUT,
                 hash_mb: int = 16):
        if not str(engine_path):
            raise ValueError("engine_path must be non-empty")
        self.engine_path = str(engine_path)
        self.timeout = _validate_timeout(timeout)
        if isinstance(hash_mb, bool) or not isinstance(hash_mb, int) or hash_mb < 1:
            raise ValueError("hash_mb must be a positive integer")
        self.hash_mb = hash_mb
        self.process: subprocess.Popen[bytes] | None = None
        self._selector: selectors.BaseSelector | None = None
        self._engine_identity: dict[str, object] = {}
        self._read_buffer = bytearray()
        self._supported_options: set[str] = set()
        self._effective_options: dict[str, int] = {}

    def __enter__(self) -> "UciTeacher":
        self._ensure_started()
        return self

    def __exit__(self, _exception_type, _exception, _traceback) -> bool:
        self.close()
        return False

    def _ensure_started(self) -> None:
        if self.process is not None:
            if self.process.poll() is None:
                return
            raise TeacherProtocolError("teacher process has already exited")

        try:
            self.process = subprocess.Popen(
                [self.engine_path],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                bufsize=0,
            )
        except FileNotFoundError as error:
            raise TeacherUnavailable(
                f"teacher executable not found: {self.engine_path}"
            ) from error
        except OSError as error:
            raise TeacherUnavailable(
                f"unable to start teacher {self.engine_path}: {error}"
            ) from error

        assert self.process.stdout is not None
        os.set_blocking(self.process.stdout.fileno(), False)
        self._selector = selectors.DefaultSelector()
        self._selector.register(self.process.stdout, selectors.EVENT_READ)
        try:
            self._send("uci")
            self._wait_for_uci()
            self._configure_options()
            self._send("isready")
            self._wait_for("readyok")
        except Exception:
            self.close()
            raise

    def _send(self, command: str) -> None:
        if self.process is None or self.process.stdin is None:
            raise TeacherProtocolError("teacher process is not running")
        if self.process.poll() is not None:
            raise TeacherProtocolError("teacher process exited unexpectedly")
        try:
            self.process.stdin.write((command + "\n").encode("utf-8"))
            self.process.stdin.flush()
        except (BrokenPipeError, OSError) as error:
            raise TeacherProtocolError(
                f"teacher closed stdin while sending {command!r}"
            ) from error

    def _readline(self, timeout: float | None = None) -> str:
        if self.process is None or self.process.stdout is None:
            raise TeacherProtocolError("teacher process is not running")
        if self._selector is None:
            raise TeacherProtocolError("teacher output is not configured")

        deadline = time.monotonic() + (
            self.timeout if timeout is None else max(0.0, timeout)
        )
        while True:
            newline = self._read_buffer.find(b"\n")
            if newline >= 0:
                raw_line = bytes(self._read_buffer[:newline])
                del self._read_buffer[: newline + 1]
                try:
                    return raw_line.decode("utf-8").rstrip("\r")
                except UnicodeDecodeError as error:
                    raise TeacherProtocolError(
                        "teacher output is not valid UTF-8"
                    ) from error

            wait = deadline - time.monotonic()
            if wait <= 0.0:
                if self.process.poll() is not None:
                    raise TeacherProtocolError(
                        "teacher exited without completing UCI"
                    )
                raise TeacherTimeout(
                    f"teacher response timed out after {max(0.0, wait):.3f}s"
                )
            if not self._selector.select(wait):
                if self.process.poll() is not None:
                    raise TeacherProtocolError(
                        "teacher exited without completing UCI"
                    )
                raise TeacherTimeout(f"teacher response timed out after {wait:.3f}s")
            try:
                chunk = os.read(self.process.stdout.fileno(), 4096)
            except BlockingIOError:
                continue
            except OSError as error:
                raise TeacherProtocolError("unable to read teacher output") from error
            if not chunk:
                raise TeacherProtocolError("teacher closed stdout unexpectedly")
            self._read_buffer.extend(chunk)

    def _wait_for_uci(self) -> None:
        deadline = time.monotonic() + self.timeout
        while True:
            line = self._readline(deadline - time.monotonic())
            if line == "uciok":
                return
            if line.startswith("id "):
                fields = line.split(maxsplit=2)
                if len(fields) == 3 and fields[1] in {"name", "author"}:
                    self._engine_identity[fields[1]] = fields[2]
            elif line.startswith("option name "):
                name = line[len("option name "):].split(" type ", 1)[0]
                self._supported_options.add(name.casefold())

    def _configure_options(self) -> None:
        requested = {"Hash": self.hash_mb, "Threads": 1, "MultiPV": 1}
        missing = [name for name in requested if name.casefold() not in self._supported_options]
        if missing:
            raise TeacherProtocolError(
                "teacher does not support required options: " + ", ".join(missing)
            )
        for name, value in requested.items():
            self._send(f"setoption name {name} value {value}")
            self._effective_options[name] = value

    def _wait_for(self, expected: str) -> None:
        deadline = time.monotonic() + self.timeout
        while True:
            if self._readline(deadline - time.monotonic()) == expected:
                return

    def score(self, fen: str, depth: int) -> TeacherScore:
        fen = _validate_fen(fen)
        depth = _validate_depth(depth)
        self._ensure_started()
        import chess

        board = chess.Board(fen)
        if not board.is_valid():
            raise TeacherProtocolError("fen is not a valid chess position")
        if board.is_checkmate():
            return TeacherScore(-MATE_SCORE_CP, -1.0, 0, "mate", 0)
        if board.is_game_over(claim_draw=True):
            return TeacherScore(0, 0.0, 0, "cp", 0)
        self._send("ucinewgame")
        self._send("isready")
        self._wait_for("readyok")
        self._send(f"position fen {fen}")
        self._send(f"go depth {depth}")

        deadline = time.monotonic() + self.timeout
        candidate: TeacherScore | None = None
        while True:
            line = self._readline(deadline - time.monotonic())
            if line.startswith("info "):
                depth_match = _DEPTH_RE.search(line)
                score_match = _SCORE_RE.search(line)
                if depth_match is None or score_match is None:
                    continue
                observed_depth = int(depth_match.group(1))
                multipv_match = _MULTIPV_RE.search(line)
                multipv = int(multipv_match.group(1)) if multipv_match else 1
                if observed_depth != depth or multipv != 1:
                    continue
                if re.search(r"\b(?:lowerbound|upperbound)\b", line):
                    continue
                kind = score_match.group(1)
                value = int(score_match.group(2))
                if kind == "cp":
                    score_cp = value
                    target = normalise_score(score_cp)
                else:
                    # UCI mate 0 means the side to move is already checkmated.
                    score_cp = MATE_SCORE_CP if value > 0 else -MATE_SCORE_CP
                    target = float(1 if value > 0 else -1)
                current = TeacherScore(
                    score_cp=score_cp,
                    target=target,
                    depth=observed_depth,
                    kind=kind,
                    value=value,
                )
                if candidate is None or current.depth >= candidate.depth:
                    candidate = current
            elif line.startswith("bestmove"):
                if candidate is None:
                    raise TeacherProtocolError(
                        f"teacher did not return an exact primary-PV score at depth {depth}"
                    )
                fields = line.split()
                if len(fields) >= 2 and fields[1] != "(none)":
                    return replace(candidate, best_move=fields[1])
                return candidate

    def identity(self) -> dict[str, object]:
        """Return stable executable and UCI identity metadata."""
        identity = dict(self._engine_identity)
        raw_path = Path(self.engine_path).expanduser()
        resolved = raw_path.resolve() if raw_path.is_file() else None
        if resolved is None:
            found = shutil.which(self.engine_path)
            if found:
                resolved = Path(found).resolve()
        identity["path"] = self.engine_path
        identity["resolved_path"] = str(resolved) if resolved is not None else None
        identity["sha256"] = (
            hashlib.sha256(resolved.read_bytes()).hexdigest()
            if resolved is not None and resolved.is_file()
            else None
        )
        identity["supported_options"] = sorted(self._supported_options)
        identity["effective_options"] = dict(self._effective_options)
        return identity

    def close(self) -> None:
        process = self.process
        if process is None:
            return
        try:
            if process.poll() is None:
                try:
                    self._send("quit")
                except TeacherError:
                    pass
                try:
                    process.wait(timeout=min(self.timeout, 1.0))
                except subprocess.TimeoutExpired:
                    process.terminate()
                    try:
                        process.wait(timeout=min(self.timeout, 1.0))
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
        finally:
            if self._selector is not None:
                self._selector.close()
                self._selector = None
            if process.stdin is not None:
                process.stdin.close()
            if process.stdout is not None:
                process.stdout.close()


def label_position(engine_path: str, fen: str, depth: int) -> float:
    """Return one normalized teacher target for a FEN."""
    with UciTeacher(engine_path) as teacher:
        return teacher.score(fen, depth).target


__all__ = [
    "DEFAULT_TIMEOUT",
    "MATE_SCORE_CP",
    "TARGET_TEMPERATURE_CP",
    "TEACHER_PARSER_VERSION",
    "TeacherError",
    "TeacherProtocolError",
    "TeacherScore",
    "TeacherTimeout",
    "TeacherUnavailable",
    "UciTeacher",
    "label_position",
    "normalise_score",
    "score_contract",
]
