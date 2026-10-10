"""Generate deterministic self-play positions and optional teacher labels."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import selectors
import shutil
import subprocess
import sys
import threading
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from collections import Counter
from typing import Iterable, Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.nnue.sample_positions import (  # noqa: E402
    MASTER_GAME_SOURCE,
    PLY_CONVENTION,
    SAMPLE_POLICY_VERSION,
    _phase,
    game_ply_of,
    zobrist_key,
)
from training.teacher import (  # noqa: E402
    MATE_SCORE_CP,
    TARGET_TEMPERATURE_CP,
    TeacherError,
    UciTeacher,
    _validate_depth,
    _validate_timeout,
    score_contract,
    TEACHER_PARSER_VERSION,
)
from training.artifacts import publish_artifacts, validate_artifact_paths  # noqa: E402
from training.run_record import build_run_record  # noqa: E402
from training.uci_activation import is_fallback_record, parse_evaluator_status  # noqa: E402
from training.nnue.network_manifest import verify_network_manifest  # noqa: E402


MANIFEST_VERSION = 1
SELFPLAY_SOURCE = 2
DEFAULT_DEPTH = 3
DEFAULT_TIMEOUT = 30.0
DEFAULT_MAX_PLIES = 512
DEFAULT_SAMPLE_MIN_PLY = 8
DEFAULT_OPENING_POLICY = "diverse-v1"
# The engine receives the root (startpos or FEN) plus every played move, including
# the opening prefix, so its repetition history matches Python adjudication.
HISTORY_POLICY = "root-plus-full-move-list-v1"
_STDERR_LIMIT = 64 * 1024
_OPENING_LINES = (
    ("ruy-lopez", ("e2e4", "e7e5", "g1f3", "b8c6", "f1b5")),
    ("italian", ("e2e4", "e7e5", "g1f3", "b8c6", "f1c4")),
    ("scotch", ("e2e4", "e7e5", "g1f3", "b8c6", "d2d4")),
    ("sicilian", ("e2e4", "c7c5", "g1f3", "d7d6", "d2d4")),
    ("french", ("e2e4", "e7e6", "d2d4", "d7d5", "b1c3")),
    ("caro-kann", ("e2e4", "c7c6", "d2d4", "d7d5", "b1c3")),
    ("queens-gambit", ("d2d4", "d7d5", "c2c4", "e7e6", "b1c3")),
    ("slav", ("d2d4", "d7d5", "c2c4", "c7c6", "g1f3")),
    ("indian", ("d2d4", "g8f6", "c2c4", "e7e6", "g1f3")),
    ("english", ("c2c4", "e7e5", "b1c3", "g8f6", "g2g3")),
    ("reti", ("g1f3", "d7d5", "c2c4", "e7e6", "g2g3")),
    ("pirc", ("e2e4", "d7d6", "d2d4", "g8f6", "b1c3")),
    ("modern", ("e2e4", "g7g6", "d2d4", "f8g7", "b1c3")),
    ("dutch", ("d2d4", "f7f5", "g1f3", "g8f6", "c2c4")),
    ("nimzo", ("d2d4", "g8f6", "c2c4", "e7e6", "b1c3")),
    ("queen-pawn", ("d2d4", "d7d5", "g1f3", "g8f6", "c1f4")),
)


def _selfplay_code_paths() -> tuple[Path, ...]:
    root = Path(__file__).resolve().parents[1]
    return tuple(root / relative for relative in (
        "training/selfplay.py", "training/teacher.py", "training/augment_positions.py",
        "training/nnue/sample_positions.py", "training/nnue/features.py",
        "training/nnue/spec.py", "training/nnue/format.py",
        "training/nnue/network_manifest.py", "training/artifacts.py", "training/run_record.py",
    ))


def _opening_cluster_id(board) -> str:
    """Stable cluster identity for a canonical base opening position."""
    return f"opening-root-v1-{zobrist_key(board):016x}"


def _verified_candidate_input_paths(candidate: dict[str, object] | None) -> dict[str, Path]:
    """Return nested local artifact references consumed by manifest verification."""
    if candidate is None:
        return {}
    result = {}
    checkpoint = candidate.get("checkpoint")
    if isinstance(checkpoint, dict) and isinstance(checkpoint.get("path"), str):
        result["candidate_checkpoint"] = Path(checkpoint["path"])
    for field in ("dataset_manifest", "config_manifest"):
        reference = candidate.get(field)
        if isinstance(reference, dict) and isinstance(reference.get("path"), str):
            result[f"candidate_{field}"] = Path(reference["path"])
    return result


class SelfPlayError(RuntimeError):
    """Base class for self-play process and data failures."""


class SelfPlayUnavailable(SelfPlayError):
    """The configured self-play executable could not be started."""


class SelfPlayProtocolError(SelfPlayError):
    """The self-play engine violated the required UCI contract."""


class SelfPlayProcessError(SelfPlayProtocolError):
    """The self-play engine exited before returning a move."""


class SelfPlayEvaluatorFallback(SelfPlayError):
    """The engine replaced the requested NNUE evaluator with classical fallback.

    Data from such a run mixes evaluator contracts and is never valid
    candidate evidence; no records are published for it.
    """


class SelfPlayTimeout(SelfPlayError):
    """The self-play engine did not return a move before the deadline."""


def _positive_integer(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be an integer") from error
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def _sample_rate(value: str) -> float:
    try:
        parsed = float(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("must be a finite number") from error
    if not math.isfinite(parsed) or not 0.0 < parsed <= 1.0:
        raise argparse.ArgumentTypeError("must be in (0, 1]")
    return parsed


def _validate_sample_policy(
    min_ply: int, sample_every: int, sample_rate: float
) -> None:
    if min_ply < 0:
        raise ValueError("min_ply must be non-negative")
    if sample_every < 1:
        raise ValueError("sample_every must be positive")
    if not math.isfinite(sample_rate) or not 0.0 < sample_rate <= 1.0:
        raise ValueError("sample_rate must be in (0, 1]")


def _validate_path(path: Path, name: str) -> Path:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"{name} is not a file: {path}")
    return path


def _format_option_value(value: object) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


class UciEngine:
    """Own one UCI process and expose bounded search calls for one game."""

    def __init__(self, engine_path: str | Path, timeout: float = DEFAULT_TIMEOUT):
        if not str(engine_path):
            raise ValueError("engine_path must be non-empty")
        self.engine_path = str(engine_path)
        self.timeout = _validate_timeout(timeout)
        self.process: subprocess.Popen[bytes] | None = None
        self._selector: selectors.BaseSelector | None = None
        self._identity: dict[str, object] = {}
        self._read_buffer = bytearray()
        self._stderr_tail = bytearray()
        self._stderr_lock = threading.Lock()
        self._stderr_thread: threading.Thread | None = None
        self._activation: dict[str, object] = {}
        self._fallback_lines: list[str] = []

    def __enter__(self) -> "UciEngine":
        self._start()
        return self

    def __exit__(self, _exception_type, _exception, _traceback) -> bool:
        self.close()
        return False

    def _start(self) -> None:
        if self.process is not None:
            if self.process.poll() is None:
                return
            raise SelfPlayProcessError("self-play engine has already exited")

        try:
            self.process = subprocess.Popen(
                [self.engine_path],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                bufsize=0,
            )
        except FileNotFoundError as error:
            raise SelfPlayUnavailable(
                f"self-play executable not found: {self.engine_path}"
            ) from error
        except OSError as error:
            raise SelfPlayUnavailable(
                f"unable to start self-play engine {self.engine_path}: {error}"
            ) from error

        assert self.process.stdout is not None
        assert self.process.stderr is not None
        self._stderr_thread = threading.Thread(
            target=self._drain_stderr, args=(self.process.stderr,), daemon=True
        )
        self._stderr_thread.start()
        os.set_blocking(self.process.stdout.fileno(), False)
        self._selector = selectors.DefaultSelector()
        self._selector.register(self.process.stdout, selectors.EVENT_READ)
        try:
            self._send("uci")
            deadline = time.monotonic() + self.timeout
            while True:
                line = self._readline(deadline - time.monotonic())
                if line == "uciok":
                    break
                if line.startswith("id "):
                    fields = line.split(maxsplit=2)
                    if len(fields) == 3 and fields[1] in {"name", "author"}:
                        self._identity[fields[1]] = fields[2]
            self._ready()
        except Exception:
            self.close()
            raise

    def _send(self, command: str) -> None:
        if self.process is None or self.process.stdin is None:
            raise SelfPlayProtocolError("self-play engine is not running")
        if self.process.poll() is not None:
            raise SelfPlayProcessError("self-play engine exited unexpectedly")
        try:
            self.process.stdin.write((command + "\n").encode("utf-8"))
            self.process.stdin.flush()
        except (BrokenPipeError, OSError) as error:
            raise SelfPlayProcessError(
                f"self-play engine closed stdin while sending {command!r}"
            ) from error

    def _drain_stderr(self, stream) -> None:
        while True:
            chunk = stream.read(4096)
            if not chunk:
                return
            with self._stderr_lock:
                self._stderr_tail.extend(chunk)
                if len(self._stderr_tail) > _STDERR_LIMIT:
                    del self._stderr_tail[:len(self._stderr_tail) - _STDERR_LIMIT]

    def _readline(self, timeout: float | None = None) -> str:
        if self.process is None or self.process.stdout is None:
            raise SelfPlayProtocolError("self-play engine is not running")
        if self._selector is None:
            raise SelfPlayProtocolError("self-play output is not configured")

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
                    raise SelfPlayProtocolError(
                        "self-play engine output is not valid UTF-8"
                    ) from error

            wait = deadline - time.monotonic()
            if wait <= 0.0:
                if self.process.poll() is not None:
                    raise SelfPlayProcessError(
                        "self-play engine exited without completing UCI"
                    )
                raise SelfPlayTimeout(
                    f"self-play engine timed out after {max(0.0, wait):.3f}s"
                )
            if not self._selector.select(wait):
                if self.process.poll() is not None:
                    raise SelfPlayProcessError(
                        "self-play engine exited without completing UCI"
                    )
                raise SelfPlayTimeout(
                    f"self-play engine timed out after {wait:.3f}s"
                )
            try:
                chunk = os.read(self.process.stdout.fileno(), 4096)
            except BlockingIOError:
                continue
            except OSError as error:
                raise SelfPlayProcessError(
                    "unable to read self-play engine output"
                ) from error
            if not chunk:
                raise SelfPlayProcessError(
                    "self-play engine closed stdout unexpectedly"
                )
            self._read_buffer.extend(chunk)

    def _ready(self) -> None:
        self._send("isready")
        self._activation = {}
        deadline = time.monotonic() + self.timeout
        while True:
            line = self._readline(deadline - time.monotonic())
            status = parse_evaluator_status(line)
            if status is not None:
                self._activation["backend"] = status["backend"]
                self._activation["fallback_evals"] = status["fallback_evals"]
            if is_fallback_record(line):
                self._fallback_lines.append(line)
            if line.startswith("info string build type "):
                match = re.fullmatch(
                    r"info string build type (Debug|Release|RelWithDebInfo|MinSizeRel) identity ([0-9a-fA-F]{64})",
                    line,
                )
                if match:
                    self._activation["build_type"] = match.group(1)
                    self._activation["build_identity"] = match.group(2).lower()
            elif line == "info string evaluator classical":
                self._activation["evaluator"] = "classical"
                self._activation["active_network_path"] = None
            elif line.startswith("info string evaluator nnue file "):
                self._activation["evaluator"] = "nnue"
                self._activation["active_network_path"] = line.removeprefix(
                    "info string evaluator nnue file "
                )
            if line == "readyok":
                self._raise_if_fallback()
                return

    def _raise_if_fallback(self) -> None:
        if self._fallback_lines:
            raise SelfPlayEvaluatorFallback(
                "engine reported NNUE runtime fallback to classical evaluation: "
                + self._fallback_lines[0]
            )

    def verify_runtime_backend(self) -> dict[str, object]:
        """Re-verify after a run that the live NNUE session never fell back."""
        confirmed = dict(self._activation)
        self._start()
        self._ready()
        after = dict(self._activation)
        self._activation = confirmed
        if after.get("backend") != "nnue" or after.get("fallback_evals") != 0:
            raise SelfPlayEvaluatorFallback(
                "post-run evaluator status is not healthy NNUE: backend "
                f"{after.get('backend')!r} fallback_evals {after.get('fallback_evals')!r}"
            )
        confirmed["post_run_backend"] = after["backend"]
        confirmed["post_run_fallback_evals"] = after["fallback_evals"]
        self._activation = confirmed
        return dict(confirmed)

    def confirm_evaluator(self, requested_network: Path | None) -> dict[str, object]:
        """Require the runtime's ready handshake to identify build and evaluator."""
        expected_path = str(requested_network.resolve()) if requested_network else None
        if not self._activation.get("build_type") or not re.fullmatch(
            r"[0-9a-f]{64}", str(self._activation.get("build_identity", ""))
        ):
            raise SelfPlayProtocolError(
                "engine isready did not report a valid build type and identity"
            )
        evaluator = self._activation.get("evaluator")
        active_path = self._activation.get("active_network_path")
        if requested_network is None:
            if evaluator != "classical":
                raise SelfPlayProtocolError(
                    "engine did not confirm the requested classical evaluator"
                )
        elif evaluator != "nnue" or not isinstance(active_path, str) or not Path(active_path).is_absolute():
            raise SelfPlayProtocolError("engine did not confirm an active NNUE file")
        elif self._activation.get("backend") != "nnue":
            raise SelfPlayProtocolError(
                "engine did not report evaluator_status backend nnue for the requested NNUE"
            )
        elif str(Path(active_path).resolve()) != expected_path:
            raise SelfPlayProtocolError(
                f"engine activated {active_path}, expected {expected_path}"
            )
        evidence = dict(self._activation)
        evidence["status"] = "confirmed"
        evidence["active_network_sha256"] = (
            _sha256(requested_network) if requested_network is not None else None
        )
        self._activation = evidence
        return dict(evidence)

    def configure(self, options: dict[str, object]) -> None:
        """Set options and wait until the engine reports ready."""
        self._start()
        # The engine may start on a default network; no NNUEFile means classical.
        if "NNUEFile" not in options:
            self._send("setoption name NNUEFile value")
        for name, value in options.items():
            self._send(f"setoption name {name} value {_format_option_value(value)}")
        self._ready()

    def new_game(self) -> None:
        self._start()
        self._send("ucinewgame")
        self._ready()

    def search(self, position: str, depth: int | None = None, *,
               nodes: int | None = None) -> str:
        if not isinstance(position, str) or not position.strip():
            raise ValueError("position must be non-empty")
        if (depth is None) == (nodes is None):
            raise ValueError("exactly one of depth or nodes is required")
        limit = (f"depth {_validate_depth(depth)}" if nodes is None
                 else f"nodes {_validate_depth(nodes)}")
        self._start()
        if "\n" in position or "\r" in position:
            raise ValueError("position must not contain newlines")
        self._send(f"position {position.strip()}")
        self._send(f"go {limit}")

        deadline = time.monotonic() + self.timeout
        while True:
            line = self._readline(deadline - time.monotonic())
            fields = line.split()
            if line.startswith("bestmove") and (
                not fields or fields[0] != "bestmove"
            ):
                raise SelfPlayProtocolError("malformed bestmove response")
            if is_fallback_record(line):
                self._fallback_lines.append(line)
            if not fields or fields[0] != "bestmove":
                continue
            if len(fields) < 2:
                raise SelfPlayProtocolError("bestmove has no move")
            self._raise_if_fallback()
            return fields[1]

    def identity(self) -> dict[str, object]:
        identity = dict(self._identity)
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
        identity["activation"] = dict(self._activation)
        with self._stderr_lock:
            identity["stderr_tail"] = self._stderr_tail.decode("utf-8", errors="replace")
        return identity

    def close(self) -> None:
        process = self.process
        if process is None:
            return
        try:
            if process.poll() is None:
                try:
                    self._send("quit")
                except SelfPlayError:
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
            for stream in (process.stdin, process.stdout, process.stderr):
                if stream is not None:
                    try:
                        stream.close()
                    except OSError:
                        pass
            if self._stderr_thread is not None:
                self._stderr_thread.join(timeout=0.2)
                self._stderr_thread = None


def parse_legal_move(board, token: str):
    """Parse a UCI move and require it to be legal in ``board``."""
    if not token or token == "0000":
        raise SelfPlayProtocolError(f"engine returned illegal bestmove {token!r}")
    try:
        move = board.parse_uci(token)
    except (AttributeError, ValueError) as error:
        raise SelfPlayProtocolError(
            f"engine returned illegal bestmove {token!r}"
        ) from error
    if move not in board.legal_moves:
        raise SelfPlayProtocolError(f"engine returned illegal bestmove {token!r}")
    return move


def _board_fen(board) -> str:
    try:
        return board.fen(en_passant="fen")
    except TypeError:
        return board.fen()


def _sample_record(
    game_id: str,
    opening_id: str,
    opening_cluster_id: str,
    board,
    ply: int,
    root_ply_offset: int,
    chooser: random.Random,
    min_ply: int,
    sample_every: int,
    sample_rate: float,
    seen: set[int],
) -> dict[str, object] | None:
    if ply < min_ply or (ply - min_ply) % sample_every != 0:
        return None
    if sample_rate < 1.0 and chooser.random() >= sample_rate:
        return None
    key = zobrist_key(board)
    if key in seen:
        return None
    seen.add(key)
    return {
        "game_id": game_id,
        "root_game_id": game_id,
        "opening_id": opening_id,
        "opening_cluster_id": opening_cluster_id,
        "fen": _board_fen(board),
        "ply": ply,
        "root_ply_offset": root_ply_offset,
        "game_ply": root_ply_offset + ply,
        "zobrist": key,
        "source": SELFPLAY_SOURCE,
        "phase": _phase(board, root_ply_offset + ply),
    }


def _outcome_fields(outcome) -> tuple[str, str]:
    return (
        outcome.result(),
        outcome.termination.name.lower().replace("_", " "),
    )


def _engine_options(
    hash_size: int, threads: int, nnue_file: Path | None
) -> dict[str, object]:
    if hash_size < 1 or hash_size > 1024:
        raise ValueError("hash_size must be in [1, 1024]")
    if threads != 1:
        raise ValueError("threads must be 1 for deterministic self-play")
    options: dict[str, object] = {
        "Hash": hash_size,
        "Threads": threads,
        "OwnBook": False,
    }
    if nnue_file is not None:
        options["NNUEFile"] = str(nnue_file)
    return options


def _load_chess():
    if sys.version_info < (3, 11):
        raise SelfPlayUnavailable(
            "self-play requires Python 3.11+; "
            f"found {sys.version_info.major}.{sys.version_info.minor}"
        )
    try:
        import chess
        import chess.pgn
    except ModuleNotFoundError as error:
        raise SelfPlayUnavailable(
            "self-play requires python-chess; install the training dependencies"
        ) from error
    return chess, chess.pgn


def _opening_schedule(
    games: int, *, seed: int, policy: str = DEFAULT_OPENING_POLICY
) -> list[dict[str, object]]:
    """Return a seeded schedule of legal, distinct opening prefixes."""
    if games < 1:
        raise ValueError("games must be positive")
    if policy == "none":
        chess, _pgn = _load_chess()
        start = chess.Board()
        root_key = zobrist_key(start)
        return [
            {"opening_id": "startpos", "opening_cluster_id": _opening_cluster_id(start),
             "opening_cluster_root_zobrist": root_key, "opening_cluster_prefix": [], "moves": []}
            for _ in range(games)
        ]
    if policy != DEFAULT_OPENING_POLICY:
        raise ValueError(f"unsupported opening policy: {policy}")
    chess, _pgn = _load_chess()
    entries = list(_OPENING_LINES)
    chooser = random.Random(seed)
    chooser.shuffle(entries)
    schedule = []
    for index in range(games):
        name, moves = entries[index % len(entries)]
        if index >= len(entries):
            cycle = index // len(entries)
            moves = tuple(moves)
        board = chess.Board()
        legal_moves = []
        for token in moves:
            move = board.parse_uci(token)
            if move not in board.legal_moves:
                raise RuntimeError(f"invalid built-in opening move {token} in {name}")
            legal_moves.append(token)
            board.push(move)
        base_prefix = list(legal_moves)
        cluster_root_key = zobrist_key(board)
        cluster_id = _opening_cluster_id(board)
        if index >= len(entries):
            choices = sorted(board.legal_moves, key=lambda move: move.uci())
            extra = choices[(cycle - 1) % len(choices)]
            legal_moves.append(extra.uci())
            board.push(extra)
        prefix_digest = hashlib.sha256(" ".join(legal_moves).encode("ascii")).hexdigest()[:10]
        opening_id = f"{name}-v1-{prefix_digest}"
        schedule.append({
            "opening_id": opening_id,
            "opening_cluster_id": cluster_id,
            "moves": legal_moves,
            "opening_cluster_prefix": base_prefix,
            "opening_cluster_root_zobrist": cluster_root_key,
        })
    return schedule


def play_game(
    engine_path: str | Path,
    *,
    game_number: int = 1,
    game_seed: int = 0,
    depth: int = DEFAULT_DEPTH,
    timeout: float = DEFAULT_TIMEOUT,
    max_plies: int = DEFAULT_MAX_PLIES,
    min_ply: int = DEFAULT_SAMPLE_MIN_PLY,
    sample_every: int = 1,
    sample_rate: float = 1.0,
    engine_options: dict[str, object] | None = None,
    start_fen: str | None = None,
    opening: dict[str, object] | None = None,
) -> dict[str, object]:
    """Play one legal game through one engine process."""
    chess, pgn = _load_chess()
    depth = _validate_depth(depth)
    timeout = _validate_timeout(timeout)
    if max_plies < 1:
        raise ValueError("max_plies must be positive")
    _validate_sample_policy(min_ply, sample_every, sample_rate)
    if game_number < 1:
        raise ValueError("game_number must be positive")

    board = chess.Board(start_fen) if start_fen else chess.Board()
    root_ply_offset = game_ply_of(board)
    root_command = f"fen {_board_fen(board)}" if start_fen else "startpos"
    played_tokens: list[str] = []
    opening = dict(opening or {"opening_id": "startpos", "moves": []})
    opening_id = str(opening.get("opening_id", "startpos"))
    opening_moves = list(opening.get("moves", []))
    cluster_prefix = list(opening.get("opening_cluster_prefix", opening_moves))
    cluster_board = chess.Board(start_fen) if start_fen else chess.Board()
    for token in cluster_prefix:
        move = parse_legal_move(cluster_board, str(token))
        cluster_board.push(move)
    cluster_root_key = zobrist_key(cluster_board)
    declared_cluster_root_key = opening.get("opening_cluster_root_zobrist")
    if declared_cluster_root_key is not None and declared_cluster_root_key != cluster_root_key:
        raise ValueError("opening cluster root key does not match its legal prefix")
    opening_cluster_id = str(opening.get("opening_cluster_id", _opening_cluster_id(cluster_board)))
    if start_fen and opening_moves:
        raise ValueError("opening prefixes cannot be combined with start_fen")
    game_id = f"selfplay-{game_seed}-{game_number}"
    game = pgn.Game()
    game.headers.update(
        {
            "Event": "chess-engine self-play",
            "Site": "local",
            "Round": str(game_number),
            "GameId": game_id,
            "Seed": str(game_seed),
            "Depth": str(depth),
            "MaxPlies": str(max_plies),
            "OpeningFEN": start_fen or "startpos",
            "OpeningId": opening_id,
            "OpeningClusterId": opening_cluster_id,
            "OpeningMoves": " ".join(opening_moves),
        }
    )
    if start_fen:
        game.headers.update({"SetUp": "1", "FEN": start_fen})

    options = dict(engine_options or {})
    node = game
    chooser = random.Random(game_seed)
    for token in opening_moves:
        move = parse_legal_move(board, str(token))
        node = node.add_variation(move)
        board.push(move)
        played_tokens.append(move.uci())
    opening_fen = _board_fen(board)
    seen: set[int] = set()
    positions: list[dict[str, object]] = []
    initial = _sample_record(
        game_id,
        opening_id,
        opening_cluster_id,
        board,
        len(board.move_stack),
        root_ply_offset,
        chooser,
        min_ply,
        sample_every,
        sample_rate,
        seen,
    )
    if initial is not None:
        positions.append(initial)

    identity: dict[str, object] = {}
    with UciEngine(engine_path, timeout=timeout) as engine:
        engine.configure(options)
        engine.new_game()
        activation = engine.confirm_evaluator(
            Path(str(options["NNUEFile"])) if "NNUEFile" in options else None
        )
        identity = engine.identity()
        for _ in range(max_plies):
            outcome = board.outcome(claim_draw=True)
            if outcome is not None:
                break
            history = f" moves {' '.join(played_tokens)}" if played_tokens else ""
            token = engine.search(f"{root_command}{history}", depth)
            move = parse_legal_move(board, token)
            node = node.add_variation(move)
            board.push(move)
            played_tokens.append(move.uci())
            ply = len(board.move_stack)
            record = _sample_record(
                game_id,
                opening_id,
                opening_cluster_id,
                board,
                ply,
                root_ply_offset,
                chooser,
                min_ply,
                sample_every,
                sample_rate,
                seen,
            )
            if record is not None:
                positions.append(record)
        if activation.get("evaluator") == "nnue":
            activation = engine.verify_runtime_backend()
            identity = engine.identity()

    outcome = board.outcome(claim_draw=True)
    if outcome is None:
        result, termination = "1/2-1/2", "move limit"
    else:
        result, termination = _outcome_fields(outcome)
    game.headers["Result"] = result
    game.headers["Termination"] = termination
    game.headers["Plies"] = str(len(board.move_stack))
    game.headers["Engine"] = str(identity.get("name", "unknown"))
    game.headers["EnginePath"] = str(engine_path)
    for name, value in options.items():
        game.headers[f"Option{name}"] = _format_option_value(value)
    pgn_text = game.accept(
        pgn.StringExporter(headers=True, variations=False, comments=False)
    )
    trajectory = [move.uci() for move in board.move_stack]
    trajectory_sha256 = hashlib.sha256(json.dumps(
        {"opening_fen": opening_fen, "moves": trajectory},
        sort_keys=True, separators=(",", ":"), allow_nan=False,
    ).encode("utf-8")).hexdigest()
    for position in positions:
        position["trajectory_sha256"] = trajectory_sha256
        position["opening_prefix"] = list(opening_moves)
        position["opening_cluster_prefix"] = cluster_prefix
        position["opening_cluster_root_zobrist"] = cluster_root_key
    return {
        "game_id": game_id,
        "game": game_number,
        "seed": game_seed,
        "result": result,
        "termination": termination,
        "plies": len(board.move_stack),
        "opening_id": opening_id,
        "opening_cluster_id": opening_cluster_id,
        "opening_prefix": opening_moves,
        "opening_cluster_prefix": cluster_prefix,
        "opening_cluster_root_zobrist": cluster_root_key,
        "opening_fen": opening_fen,
        "root_ply_offset": root_ply_offset,
        "trajectory_sha256": trajectory_sha256,
        "root_game_id": game_id,
        "pgn": pgn_text,
        "positions": positions,
        "engine": identity,
        "activation": activation,
    }


def _record_key(record: dict[str, object]) -> tuple[str, object]:
    fen = record.get("fen")
    if isinstance(fen, str) and fen.strip():
        try:
            import chess
        except ModuleNotFoundError as error:
            if "zobrist" not in record:
                raise SelfPlayUnavailable(
                    "FEN deduplication requires python-chess"
                ) from error
        else:
            try:
                board = chess.Board(fen.strip())
            except ValueError as error:
                raise ValueError("record contains an invalid FEN") from error
            key = zobrist_key(board)
            if "zobrist" in record:
                try:
                    supplied = int(record["zobrist"])
                except (TypeError, ValueError) as error:
                    raise ValueError("record zobrist must be an integer") from error
                if supplied != key:
                    raise ValueError("record zobrist does not match its FEN")
            return "zobrist", key

    if "zobrist" in record:
        try:
            return "zobrist", int(record["zobrist"])
        except (TypeError, ValueError) as error:
            raise ValueError("record zobrist must be an integer") from error
    raise ValueError("record must contain a non-empty fen or zobrist")


def _normalise_record(record: dict[str, object], default_source: int) -> dict[str, object]:
    if not isinstance(record, dict):
        raise ValueError("position records must be JSON objects")
    value = dict(record)
    value["source"] = int(value.get("source", default_source))
    if value["source"] < 0 or value["source"] > 255:
        raise ValueError("record source must be in [0, 255]")
    phase = value.get("phase")
    if not isinstance(phase, str) or not phase:
        raise ValueError("record must contain a non-empty phase")
    if "zobrist" not in value and (
        not isinstance(value.get("fen"), str) or not value["fen"].strip()
    ):
        raise ValueError("record must contain a non-empty fen or zobrist")
    if "target" in value:
        try:
            target = float(value["target"])
        except (TypeError, ValueError) as error:
            raise ValueError("record target must be finite") from error
        if not math.isfinite(target):
            raise ValueError("record target must be finite")
    return value


def _deduplicate(records: Iterable[dict[str, object]]) -> list[dict[str, object]]:
    seen: set[tuple[str, object]] = set()
    unique = []
    for record in records:
        value = _normalise_record(record, MASTER_GAME_SOURCE)
        key = _record_key(value)
        if key in seen:
            continue
        seen.add(key)
        unique.append(value)
    return unique


def mix_records(
    selfplay_records: Sequence[dict[str, object]],
    master_records: Sequence[dict[str, object]] = (),
    *,
    seed: int = 0,
) -> list[dict[str, object]]:
    """Deduplicate while preserving all unique records by default."""
    return mix_records_with_audit(selfplay_records, master_records, seed=seed)[0]


def _distribution_counts(records: Sequence[dict[str, object]]) -> dict[str, object]:
    source = Counter(str(record.get("source", "unknown")) for record in records)
    phase = Counter(str(record.get("phase", "unknown")) for record in records)
    side = Counter()
    material = Counter()
    phase_side_material = Counter()
    target_sign = Counter()
    for record in records:
        try:
            import chess
            board = chess.Board(str(record["fen"]))
            side_name = "white" if board.turn else "black"
            side[side_name] += 1
            material_cp = sum(
                len(board.pieces(piece, color)) * value
                for piece, value in ((chess.PAWN, 100), (chess.KNIGHT, 320),
                                     (chess.BISHOP, 330), (chess.ROOK, 500),
                                     (chess.QUEEN, 900))
                for color in (chess.WHITE, chess.BLACK)
            )
            material_band = "low" if material_cp <= 1500 else "mid" if material_cp <= 5000 else "high"
            phase_side_material[f"{record.get('phase', 'unknown')}|{side_name}|{material_band}"] += 1
            material[material_band] += 1
        except (KeyError, ValueError, ModuleNotFoundError):
            side["unknown"] += 1
            material["unknown"] += 1
            phase_side_material["unknown"] += 1
        try:
            target = float(record["target"])
            target_sign["positive" if target > 0 else "negative" if target < 0 else "zero"] += 1
        except (KeyError, TypeError, ValueError):
            target_sign["unlabeled"] += 1
    return {
        "source": dict(sorted(source.items())),
        "phase": dict(sorted(phase.items())),
        "side_to_move": dict(sorted(side.items())),
        "material": dict(sorted(material.items())),
        "phase_side_material": dict(sorted(phase_side_material.items())),
        "target_sign": dict(sorted(target_sign.items())),
    }


def mix_records_with_audit(
    selfplay_records: Sequence[dict[str, object]],
    master_records: Sequence[dict[str, object]] = (),
    *, seed: int = 0, max_per_bucket: int | None = None,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    """Deduplicate and optionally cap dominant source/phase buckets, with an audit."""
    if max_per_bucket is not None and max_per_bucket < 1:
        raise ValueError("max_per_bucket must be positive")
    raw = list(selfplay_records) + list(master_records)
    normalized = [_normalise_record(row, MASTER_GAME_SOURCE) for row in raw]
    before = _distribution_counts(normalized)
    seen: set[tuple[str, object]] = set()
    unique: list[dict[str, object]] = []
    duplicate_count = 0
    for row in normalized:
        key = _record_key(row)
        if key in seen:
            duplicate_count += 1
            continue
        seen.add(key)
        unique.append(row)
    discarded_cap = 0
    if max_per_bucket is not None:
        groups: dict[tuple[int, str], list[dict[str, object]]] = defaultdict(list)
        for row in unique:
            groups[(int(row["source"]), str(row["phase"]))].append(row)
        chooser = random.Random(seed)
        keep: set[int] = set()
        for rows in groups.values():
            if len(rows) <= max_per_bucket:
                keep.update(id(row) for row in rows)
                continue
            selected = set(chooser.sample(range(len(rows)), max_per_bucket))
            keep.update(id(row) for index, row in enumerate(rows) if index in selected)
            discarded_cap += len(rows) - max_per_bucket
        unique = [row for row in unique if id(row) in keep]
    audit = {
        "policy": "deduplicate-preserve-all" if max_per_bucket is None else "cap-dominant-source-phase-buckets",
        "seed": seed,
        "max_per_bucket": max_per_bucket,
        "before": before,
        "after": _distribution_counts(unique),
        "input_record_count": len(raw),
        "output_record_count": len(unique),
        "discard_reasons": {"duplicate_zobrist": duplicate_count, "bucket_cap": discarded_cap},
    }
    return unique, audit


def _read_records(path: Path) -> list[dict[str, object]]:
    records = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"invalid JSONL at line {line_number}") from error
            records.append(_normalise_record(record, MASTER_GAME_SOURCE))
    return records


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _temporary_path(path: Path, suffix: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(
        mode="wb",
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=suffix,
        delete=False,
    )
    handle.close()
    return Path(handle.name)


def _publish_files(staged_files: Sequence[tuple[Path, Path]]) -> None:
    """Replace a set of outputs with rollback and publish the manifest last."""
    publish_artifacts(staged_files, manifest_last=staged_files[-1][1] if staged_files else None)


def _write_records(path: Path, records: Iterable[dict[str, object]]) -> None:
    with Path(path).open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(
                json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n"
            )


def _label_records(
    records: Sequence[dict[str, object]],
    engine_path: str | Path,
    depth: int,
    timeout: float,
    output_scale: float,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    depth = _validate_depth(depth)
    timeout = _validate_timeout(timeout)
    try:
        output_scale = float(output_scale)
    except (TypeError, ValueError) as error:
        raise ValueError("output_scale must be a finite positive number") from error
    if not math.isfinite(output_scale) or output_scale <= 0.0:
        raise ValueError("output_scale must be a finite positive number")

    labeled = []
    with UciTeacher(engine_path, timeout=timeout) as teacher:
        for index, record in enumerate(records, 1):
            fen = record.get("fen")
            if not isinstance(fen, str) or not fen.strip():
                raise ValueError(
                    f"self-play record {index} has no non-empty fen"
                )
            try:
                result = teacher.score(fen, depth)
            except TeacherError as error:
                raise type(error)(f"self-play record {index}: {error}") from error
            value = dict(record)
            value.update(
                {
                    "teacher_score_cp": result.score_cp,
                    "target": result.target,
                    "target_scale": 1.0 / output_scale,
                    "teacher_depth": result.depth,
                    "teacher_score": {
                        "kind": result.kind,
                        "value": result.value,
                    },
                }
            )
            labeled.append(value)
        identity = teacher.identity()

    return labeled, {
        "path": identity.get("path"),
        "resolved_path": identity.get("resolved_path"),
        "sha256": identity.get("sha256"),
        "identity": {
            key: value
            for key, value in identity.items()
            if key in {"name", "author", "supported_options", "effective_options"}
        },
        "configuration": {
            "depth": depth,
            "timeout_seconds": timeout,
            "output_scale": output_scale,
            "target_scale": 1.0 / output_scale,
            "temperature_cp": TARGET_TEMPERATURE_CP,
            "mate_score_cp": MATE_SCORE_CP,
            "hash_mb": 16,
            "threads": 1,
            "multipv": 1,
            "cache_reset": "ucinewgame_and_isready_before_each_position",
            "position_order": "input_jsonl_order",
            "terminal_policy": "checkmate_minus_one_other_game_over_zero",
        },
        "effective_options": identity.get("effective_options", {}),
        "supported_options": identity.get("supported_options", []),
        "parser": {
            "version": TEACHER_PARSER_VERSION,
            "teacher_source_sha256": _sha256(Path(__file__).with_name("teacher.py")),
            "labeler_source_sha256": _sha256(Path(__file__).resolve()),
        },
        "label_transform": {
            "name": "tanh_score_over_two_temperature",
            "temperature_cp": TARGET_TEMPERATURE_CP,
            "target_scale": 1.0 / output_scale,
            "mate_score_cp": MATE_SCORE_CP,
        },
        "score_contract": score_contract(1.0 / output_scale),
    }


def _counts(records: Sequence[dict[str, object]]) -> tuple[dict[str, int], dict[str, int]]:
    sources: dict[str, int] = defaultdict(int)
    phases: dict[str, int] = defaultdict(int)
    for record in records:
        sources[str(record["source"])] += 1
        phases[str(record["phase"])] += 1
    return dict(sorted(sources.items())), dict(sorted(phases.items()))


def run_selfplay(
    engine_path: str | Path,
    *,
    games: int = 1,
    depth: int = DEFAULT_DEPTH,
    timeout: float = DEFAULT_TIMEOUT,
    max_plies: int = DEFAULT_MAX_PLIES,
    seed: int = 0,
    output: Path = Path("training/selfplay-positions.jsonl"),
    pgn: Path | None = None,
    manifest: Path | None = None,
    min_ply: int = DEFAULT_SAMPLE_MIN_PLY,
    sample_every: int = 1,
    sample_rate: float = 1.0,
    hash_size: int = 16,
    threads: int = 1,
    nnue_file: Path | None = None,
    teacher_path: str | Path | None = None,
    teacher_depth: int | None = None,
    teacher_timeout: float = 10.0,
    output_scale: float = 1.0,
    master_positions: Path | None = None,
    start_fen: str | None = None,
    opening_policy: str = DEFAULT_OPENING_POLICY,
    max_per_bucket: int | None = None,
    invocation: Sequence[str] | None = None,
    invocation_source: str = "reconstructed",
) -> dict[str, object]:
    """Generate and publish one complete, reproducible self-play shard."""
    engine_path = _validate_path(Path(engine_path), "self-play engine")
    if games < 1:
        raise ValueError("games must be positive")
    depth = _validate_depth(depth)
    timeout = _validate_timeout(timeout)
    if max_plies < 1:
        raise ValueError("max_plies must be positive")
    _validate_sample_policy(min_ply, sample_every, sample_rate)
    if nnue_file is not None:
        nnue_file = _validate_path(Path(nnue_file), "NNUE file")
    options = _engine_options(hash_size, threads, nnue_file)
    output = Path(output)
    pgn = Path(pgn) if pgn is not None else output.with_suffix(".pgn")
    manifest = (
        Path(manifest)
        if manifest is not None
        else output.with_suffix(".manifest.json")
    )
    teacher_resolved = None
    if teacher_path is not None:
        teacher_resolved = _validate_path(Path(teacher_path), "teacher engine")
    master_resolved = _validate_path(Path(master_positions), "master positions") if master_positions else None
    candidate_manifest = nnue_file.with_suffix(".manifest.json") if nnue_file else None
    input_paths = [engine_path]
    if nnue_file:
        input_paths.extend([nnue_file, candidate_manifest])
    if teacher_resolved:
        input_paths.append(teacher_resolved)
    if master_resolved:
        input_paths.append(master_resolved)
    candidate_identity = (
        verify_network_manifest(nnue_file, candidate_manifest, allow_fixture=False)
        if nnue_file is not None else None
    )
    nested_inputs = _verified_candidate_input_paths(candidate_identity)
    input_paths.extend(nested_inputs.values())
    code_paths = _selfplay_code_paths()
    input_paths.extend(code_paths)
    validate_artifact_paths(input_paths, [output, pgn, manifest])
    if start_fen:
        chess, _pgn = _load_chess()
        base = chess.Board(start_fen)
        if not base.is_valid():
            raise ValueError("start_fen is invalid")
        cluster_key = zobrist_key(base)
        cluster_id = _opening_cluster_id(base)
        opening_id = f"startfen-v1-{cluster_key:016x}"
        schedule = [{"opening_id": opening_id, "opening_cluster_id": cluster_id,
                     "opening_cluster_root_zobrist": cluster_key,
                     "opening_cluster_prefix": [], "moves": []} for _ in range(games)]
    else:
        schedule = _opening_schedule(games, seed=seed, policy=opening_policy)

    generated_games = []
    selfplay_records: list[dict[str, object]] = []
    engine_identity: dict[str, object] | None = None
    game_seeds = [seed + index for index in range(games)]
    for index, game_seed in enumerate(game_seeds, 1):
        game = play_game(
            engine_path,
            game_number=index,
            game_seed=game_seed,
            depth=depth,
            timeout=timeout,
            max_plies=max_plies,
            min_ply=min_ply,
            sample_every=sample_every,
            sample_rate=sample_rate,
            engine_options=options,
            start_fen=start_fen,
            opening=schedule[index - 1],
        )
        generated_games.append(game)
        selfplay_records.extend(game["positions"])
        if engine_identity is None:
            engine_identity = dict(game["engine"])
        elif (
            game["engine"].get("sha256") != engine_identity.get("sha256")
            or game["activation"].get("build_type")
            != generated_games[0]["activation"].get("build_type")
            or game["activation"].get("build_identity")
            != generated_games[0]["activation"].get("build_identity")
        ):
            raise SelfPlayProtocolError(
                "engine binary/build identity changed between self-play games"
            )

    master_records = _read_records(master_resolved) if master_resolved else []
    master_positions_sha256 = (
        _sha256(master_resolved) if master_resolved else None
    )
    nnue_file_sha256 = _sha256(nnue_file) if nnue_file else None
    records, mixing_audit = mix_records_with_audit(
        selfplay_records, master_records, seed=seed, max_per_bucket=max_per_bucket
    )
    teacher_manifest: dict[str, object] | None = None
    if teacher_resolved is not None:
        records, teacher_manifest = _label_records(
            records,
            teacher_resolved,
            teacher_depth if teacher_depth is not None else depth,
            teacher_timeout,
            output_scale,
        )
    mixing_audit["after_labeling"] = _distribution_counts(records)

    output.parent.mkdir(parents=True, exist_ok=True)
    pgn.parent.mkdir(parents=True, exist_ok=True)
    manifest.parent.mkdir(parents=True, exist_ok=True)
    temporary_paths: list[Path] = []
    try:
        temporary_output = _temporary_path(output, ".tmp")
        temporary_paths.append(temporary_output)
        temporary_pgn = _temporary_path(pgn, ".tmp")
        temporary_paths.append(temporary_pgn)
        temporary_manifest = _temporary_path(manifest, ".tmp")
        temporary_paths.append(temporary_manifest)
        _write_records(temporary_output, records)
        pgn_text = "\n\n".join(game["pgn"] for game in generated_games)
        temporary_pgn.write_text(
            pgn_text + ("\n" if pgn_text else ""), encoding="utf-8"
        )
        source_counts, phase_counts = _counts(records)
        manifest_payload: dict[str, object] = {
            "manifest_version": MANIFEST_VERSION,
            "kind": "selfplay-shard",
            "record_count": len(records),
            "game_count": len(generated_games),
            "seed": seed,
            "replay": {
                "deterministic": True,
                "game_seeds": game_seeds,
                "engine_search": "uci go depth",
                "history_policy": HISTORY_POLICY,
                "sample_policy_version": SAMPLE_POLICY_VERSION,
                "start_fen": start_fen or "startpos",
                "configuration": {
                    "depth": depth,
                    "timeout_seconds": timeout,
                    "max_plies": max_plies,
                    "max_plies_after_opening_prefix": max_plies,
                    "hash": hash_size,
                    "threads": threads,
                    "nnue_file": str(nnue_file) if nnue_file else None,
                    "nnue_file_sha256": nnue_file_sha256,
                    "own_book": False,
                    "opening_policy": "none" if start_fen else opening_policy,
                    "max_per_bucket": max_per_bucket,
                },
            },
            "selfplay": {
                "engine": str(engine_path),
                "engine_identity": engine_identity or {},
                "configuration": {
                    "depth": depth,
                    "timeout_seconds": timeout,
                    "max_plies": max_plies,
                    "max_plies_after_opening_prefix": max_plies,
                    "hash": hash_size,
                    "threads": threads,
                    "nnue_file": str(nnue_file) if nnue_file else None,
                    "nnue_file_sha256": nnue_file_sha256,
                    "network_manifest": str(candidate_manifest) if candidate_manifest else None,
                    "network_manifest_sha256": _sha256(candidate_manifest) if candidate_manifest else None,
                    "own_book": False,
                    "history_policy": HISTORY_POLICY,
                },
                "sample_policy": {
                    "version": SAMPLE_POLICY_VERSION,
                    "ply_convention": PLY_CONVENTION,
                    "min_ply": min_ply,
                    "sample_every": sample_every,
                    "sample_rate": sample_rate,
                },
            },
            "teacher": teacher_manifest,
            "candidate_network_manifest": candidate_identity,
            "sources": {
                "selfplay": SELFPLAY_SOURCE,
                "master-game": MASTER_GAME_SOURCE,
                "counts": source_counts,
            },
            "phases": phase_counts,
            "mixing": {
                "master_positions": str(master_resolved)
                if master_resolved
                else None,
                "master_positions_sha256": master_positions_sha256,
                "deduplicate_key": "zobrist, falling back to fen",
                "audit": mixing_audit,
            },
            "games": [
                {
                    key: game[key]
                    for key in ("game_id", "game", "seed", "result", "termination", "plies",
                                "root_game_id", "opening_id", "opening_cluster_id",
                                "opening_prefix", "opening_cluster_prefix",
                                "opening_cluster_root_zobrist", "root_ply_offset",
                                "trajectory_sha256", "activation")
                }
                for game in generated_games
            ],
            "outputs": {
                "positions": {
                    "path": str(output),
                    "sha256": _sha256(temporary_output),
                },
                "pgn": {"path": str(pgn), "sha256": _sha256(temporary_pgn)},
            },
        }
        manifest_payload["root_game_isolation"] = {
            "grouping_key": "root_game_id",
            "opening_cluster_key": "opening_cluster_id",
            "game_root_ids": [game["root_game_id"] for game in generated_games],
            "opening_clusters": sorted({game["opening_cluster_id"] for game in generated_games}),
            "opening_cluster_root_zobrist": {
                game["opening_cluster_id"]: game["opening_cluster_root_zobrist"]
                for game in generated_games
            },
            "continuations_preserve_parent_root": True,
        }
        if teacher_manifest is not None:
            manifest_payload.update({
                "label_config": teacher_manifest["configuration"],
                "parser": teacher_manifest["parser"],
                "label_transform": teacher_manifest["label_transform"],
                "score_contract": teacher_manifest["score_contract"],
            })
        manifest_payload["run_record"] = build_run_record(
            tool="selfplay-v1",
            seed=seed,
            config={
                "games": games, "depth": depth, "timeout_seconds": timeout,
                "max_plies": max_plies,
                "max_plies_after_opening_prefix": max_plies,
                "history_policy": HISTORY_POLICY,
                "sample_policy": {"version": SAMPLE_POLICY_VERSION, "min_ply": min_ply,
                "sample_every": sample_every, "sample_rate": sample_rate},
                "hash": hash_size, "threads": threads,
                "opening_policy": "none" if start_fen else opening_policy,
                "max_per_bucket": max_per_bucket,
                "nnue_path": str(nnue_file) if nnue_file else None,
                "teacher_path": str(teacher_resolved) if teacher_resolved else None,
                "deterministic": True,
            },
            input_paths={
                **{"engine": engine_path},
                **({"network": nnue_file, "network_manifest": candidate_manifest} if nnue_file and candidate_manifest else {}),
                **nested_inputs,
                **({"teacher": teacher_resolved} if teacher_resolved else {}),
                **({"master_positions": master_resolved} if master_resolved else {}),
            },
            invocation=tuple(invocation) if invocation is not None else (
                "run_selfplay", str(engine_path), "--output", str(output), "--manifest", str(manifest)),
            invocation_source=invocation_source,
            code_paths=code_paths,
        )
        temporary_manifest.write_text(
            json.dumps(manifest_payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        _publish_files(
            [
                (temporary_output, output),
                (temporary_pgn, pgn),
                (temporary_manifest, manifest),
            ]
        )
        temporary_paths.clear()
    finally:
        for path in temporary_paths:
            path.unlink(missing_ok=True)
    return manifest_payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", nargs="?", type=Path)
    parser.add_argument("--engine", dest="engine_option", type=Path)
    parser.add_argument("--games", type=_positive_integer, default=1)
    parser.add_argument("--depth", type=_positive_integer, default=DEFAULT_DEPTH)
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT)
    parser.add_argument("--max-plies", type=_positive_integer, default=DEFAULT_MAX_PLIES)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("training/selfplay-positions.jsonl"))
    parser.add_argument("--pgn", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--min-ply", type=int, default=DEFAULT_SAMPLE_MIN_PLY)
    parser.add_argument("--sample-every", type=_positive_integer, default=1)
    parser.add_argument("--sample-rate", type=_sample_rate, default=1.0)
    parser.add_argument("--hash", dest="hash_size", type=_positive_integer, default=16)
    parser.add_argument("--threads", type=_positive_integer, default=1)
    parser.add_argument("--nnue-file", type=Path)
    parser.add_argument("--teacher", "--teacher-engine", dest="teacher", type=Path)
    parser.add_argument("--teacher-depth", type=_positive_integer)
    parser.add_argument("--teacher-timeout", type=float, default=10.0)
    parser.add_argument("--output-scale", type=float, default=1.0)
    parser.add_argument("--master-positions", type=Path)
    parser.add_argument("--start-fen")
    parser.add_argument("--opening-policy", choices=(DEFAULT_OPENING_POLICY, "none"), default=DEFAULT_OPENING_POLICY)
    parser.add_argument("--max-per-bucket", type=_positive_integer)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    engine_path = args.engine or args.engine_option
    if engine_path is None:
        print("self-play failed: an engine path is required", file=sys.stderr)
        return 2
    try:
        payload = run_selfplay(
            engine_path,
            games=args.games,
            depth=args.depth,
            timeout=args.timeout,
            max_plies=args.max_plies,
            seed=args.seed,
            output=args.output,
            pgn=args.pgn,
            manifest=args.manifest,
            min_ply=args.min_ply,
            sample_every=args.sample_every,
            sample_rate=args.sample_rate,
            hash_size=args.hash_size,
            threads=args.threads,
            nnue_file=args.nnue_file,
            teacher_path=args.teacher,
            teacher_depth=args.teacher_depth,
            teacher_timeout=args.teacher_timeout,
            output_scale=args.output_scale,
            master_positions=args.master_positions,
            start_fen=args.start_fen,
            opening_policy=args.opening_policy,
            max_per_bucket=args.max_per_bucket,
            invocation=tuple(sys.argv if argv is None else argv),
            invocation_source="captured",
        )
    except SelfPlayEvaluatorFallback as error:
        print(f"self-play REJECTED (NNUE runtime fallback; no data published): {error}",
              file=sys.stderr)
        return 3
    except (OSError, SelfPlayError, TeacherError, ValueError) as error:
        print(f"self-play failed: {error}", file=sys.stderr)
        return 1
    print(f"self-play positions: {args.output}")
    print(f"self-play PGN: {args.pgn or args.output.with_suffix('.pgn')}")
    print(f"self-play manifest: {args.manifest or args.output.with_suffix('.manifest.json')}")
    print(f"records: {payload['record_count']} games: {payload['game_count']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "DEFAULT_DEPTH",
    "DEFAULT_MAX_PLIES",
    "DEFAULT_SAMPLE_MIN_PLY",
    "DEFAULT_TIMEOUT",
    "MANIFEST_VERSION",
    "SELFPLAY_SOURCE",
    "SelfPlayError",
    "SelfPlayEvaluatorFallback",
    "SelfPlayProcessError",
    "SelfPlayProtocolError",
    "SelfPlayTimeout",
    "SelfPlayUnavailable",
    "UciEngine",
    "build_parser",
    "main",
    "mix_records",
    "parse_legal_move",
    "play_game",
    "run_selfplay",
]
