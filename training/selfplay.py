"""Generate deterministic self-play positions and optional teacher labels."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import selectors
import shutil
import subprocess
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.nnue.sample_positions import (  # noqa: E402
    MASTER_GAME_SOURCE,
    _phase,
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
)


MANIFEST_VERSION = 1
SELFPLAY_SOURCE = 2
DEFAULT_DEPTH = 3
DEFAULT_TIMEOUT = 30.0
DEFAULT_MAX_PLIES = 512
DEFAULT_SAMPLE_MIN_PLY = 8


class SelfPlayError(RuntimeError):
    """Base class for self-play process and data failures."""


class SelfPlayUnavailable(SelfPlayError):
    """The configured self-play executable could not be started."""


class SelfPlayProtocolError(SelfPlayError):
    """The self-play engine violated the required UCI contract."""


class SelfPlayProcessError(SelfPlayProtocolError):
    """The self-play engine exited before returning a move."""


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
                stderr=subprocess.DEVNULL,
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
        deadline = time.monotonic() + self.timeout
        while self._readline(deadline - time.monotonic()) != "readyok":
            pass

    def configure(self, options: dict[str, object]) -> None:
        """Set options and wait until the engine reports ready."""
        self._start()
        for name, value in options.items():
            self._send(f"setoption name {name} value {_format_option_value(value)}")
        self._ready()

    def new_game(self) -> None:
        self._start()
        self._send("ucinewgame")
        self._ready()

    def search(self, position: str, depth: int) -> str:
        if not isinstance(position, str) or not position.strip():
            raise ValueError("position must be non-empty")
        depth = _validate_depth(depth)
        self._start()
        if "\n" in position or "\r" in position:
            raise ValueError("position must not contain newlines")
        self._send(f"position {position.strip()}")
        self._send(f"go depth {depth}")

        deadline = time.monotonic() + self.timeout
        while True:
            line = self._readline(deadline - time.monotonic())
            fields = line.split()
            if line.startswith("bestmove") and (
                not fields or fields[0] != "bestmove"
            ):
                raise SelfPlayProtocolError("malformed bestmove response")
            if not fields or fields[0] != "bestmove":
                continue
            if len(fields) < 2:
                raise SelfPlayProtocolError("bestmove has no move")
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
            for stream in (process.stdin, process.stdout):
                if stream is not None:
                    try:
                        stream.close()
                    except OSError:
                        pass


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
    board,
    ply: int,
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
        "fen": _board_fen(board),
        "ply": ply,
        "zobrist": key,
        "source": SELFPLAY_SOURCE,
        "phase": _phase(board, ply),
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
        }
    )
    if start_fen:
        game.headers.update({"SetUp": "1", "FEN": start_fen})

    options = dict(engine_options or {})
    node = game
    chooser = random.Random(game_seed)
    seen: set[int] = set()
    positions: list[dict[str, object]] = []
    initial = _sample_record(
        game_id,
        board,
        0,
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
        identity = engine.identity()
        for _ in range(max_plies):
            outcome = board.outcome(claim_draw=True)
            if outcome is not None:
                break
            token = engine.search(f"fen {_board_fen(board)}", depth)
            move = parse_legal_move(board, token)
            node = node.add_variation(move)
            board.push(move)
            ply = len(board.move_stack)
            record = _sample_record(
                game_id,
                board,
                ply,
                chooser,
                min_ply,
                sample_every,
                sample_rate,
                seen,
            )
            if record is not None:
                positions.append(record)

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
    return {
        "game_id": game_id,
        "game": game_number,
        "seed": game_seed,
        "result": result,
        "termination": termination,
        "plies": len(board.move_stack),
        "pgn": pgn_text,
        "positions": positions,
        "engine": identity,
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
    """Deduplicate, then equalize each non-empty source/phase bucket."""
    unique = _deduplicate(
        list(selfplay_records) + list(master_records)
    )
    sources = {int(record["source"]) for record in unique}
    if not ({SELFPLAY_SOURCE, MASTER_GAME_SOURCE} <= sources):
        return unique

    groups: dict[tuple[int, str], list[tuple[int, dict[str, object]]]] = defaultdict(list)
    for index, record in enumerate(unique):
        groups[(int(record["source"]), str(record["phase"]))].append(
            (index, record)
        )
    target = min(len(group) for group in groups.values())
    chooser = random.Random(seed)
    keep: set[int] = set()
    for group in groups.values():
        if len(group) <= target:
            keep.update(index for index, _record in group)
            continue
        selected = chooser.sample(range(len(group)), target)
        keep.update(group[index][0] for index in selected)
    return [record for index, record in enumerate(unique) if index in keep]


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
    backups: dict[Path, Path] = {}
    published: list[Path] = []
    try:
        for staged, target in staged_files:
            if target.exists():
                backup = _temporary_path(target, ".bak")
                try:
                    os.replace(target, backup)
                except Exception:
                    backup.unlink(missing_ok=True)
                    raise
                backups[target] = backup
            os.replace(staged, target)
            published.append(target)
    except Exception:
        for target in reversed(published):
            target.unlink(missing_ok=True)
        for target, backup in backups.items():
            if backup.exists():
                try:
                    os.replace(backup, target)
                except OSError:
                    pass
        raise
    else:
        for backup in backups.values():
            backup.unlink(missing_ok=True)


def _write_records(path: Path, records: Iterable[dict[str, object]]) -> None:
    with Path(path).open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(
                json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n"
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
            if key in {"name", "author"}
        },
        "configuration": {
            "depth": depth,
            "timeout_seconds": timeout,
            "output_scale": output_scale,
            "target_scale": 1.0 / output_scale,
            "temperature_cp": TARGET_TEMPERATURE_CP,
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
    if len({output, pgn, manifest}) != 3:
        raise ValueError("output, pgn, and manifest paths must differ")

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
        )
        generated_games.append(game)
        selfplay_records.extend(game["positions"])
        if engine_identity is None:
            engine_identity = dict(game["engine"])

    master_records = _read_records(master_positions) if master_positions else []
    master_positions_sha256 = (
        _sha256(master_positions) if master_positions else None
    )
    nnue_file_sha256 = _sha256(nnue_file) if nnue_file else None
    records = mix_records(selfplay_records, master_records, seed=seed)
    teacher_manifest: dict[str, object] | None = None
    if teacher_path is not None:
        teacher_path = _validate_path(Path(teacher_path), "teacher engine")
        records, teacher_manifest = _label_records(
            records,
            teacher_path,
            teacher_depth if teacher_depth is not None else depth,
            teacher_timeout,
            output_scale,
        )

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
                "start_fen": start_fen or "startpos",
                "configuration": {
                    "depth": depth,
                    "timeout_seconds": timeout,
                    "max_plies": max_plies,
                    "hash": hash_size,
                    "threads": threads,
                    "nnue_file": str(nnue_file) if nnue_file else None,
                    "nnue_file_sha256": nnue_file_sha256,
                    "own_book": False,
                },
            },
            "selfplay": {
                "engine": str(engine_path),
                "engine_identity": engine_identity or {},
                "configuration": {
                    "depth": depth,
                    "timeout_seconds": timeout,
                    "max_plies": max_plies,
                    "hash": hash_size,
                    "threads": threads,
                    "nnue_file": str(nnue_file) if nnue_file else None,
                    "nnue_file_sha256": nnue_file_sha256,
                    "own_book": False,
                },
                "sample_policy": {
                    "min_ply": min_ply,
                    "sample_every": sample_every,
                    "sample_rate": sample_rate,
                },
            },
            "teacher": teacher_manifest,
            "sources": {
                "selfplay": SELFPLAY_SOURCE,
                "master-game": MASTER_GAME_SOURCE,
                "counts": source_counts,
            },
            "phases": phase_counts,
            "mixing": {
                "master_positions": str(master_positions)
                if master_positions
                else None,
                "master_positions_sha256": master_positions_sha256,
                "deduplicate_key": "zobrist, falling back to fen",
                "balance": "equal non-empty source/phase buckets",
            },
            "games": [
                {
                    key: game[key]
                    for key in ("game_id", "game", "seed", "result", "termination", "plies")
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
        temporary_manifest.write_text(
            json.dumps(manifest_payload, indent=2, sort_keys=True) + "\n",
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
        )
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
