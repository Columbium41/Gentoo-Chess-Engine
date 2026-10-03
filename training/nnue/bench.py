"""Run bounded, identity-checked NNUE search diagnostics and write a TSV report."""

from __future__ import annotations

import argparse
import csv
import hashlib
import math
import os
import platform
import re
import select
import subprocess
import sys
import tempfile
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import TextIO

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

try:
    import chess
except ImportError:  # pragma: no cover - surfaced in report
    chess = None

try:
    from training.artifacts import publish_artifacts, transitive_provenance_paths, validate_artifact_paths
    from training.nnue.network_manifest import verify_network_manifest
    from training.run_record import build_run_record
    from training.uci_activation import (
        EvaluatorFallbackError, is_fallback_record, parse_evaluator_status)
except ModuleNotFoundError:
    from ..artifacts import publish_artifacts, transitive_provenance_paths, validate_artifact_paths
    from .network_manifest import verify_network_manifest
    from ..run_record import build_run_record
    from ..uci_activation import EvaluatorFallbackError, is_fallback_record, parse_evaluator_status


HANDSHAKE_TIMEOUT = 10.0
SEARCH_TIMEOUT = 60.0
HELPER_TIMEOUT = 120.0
_IDENTITY = re.compile(r"^info string build type (\S+) identity ([0-9a-fA-F]{64})$")
_ACTIVE_NNUE = re.compile(r"^info string evaluator nnue file (.+)$")


class ReportPathRejected(ValueError):
    """The requested report path collides with an input; no report is written."""


@dataclass
class PositionRecord:
    fen: str
    identifier: str
    depth: int
    expected: tuple[str, ...]
    line_number: int


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _parse_operations(text: str, path: Path, line: int) -> tuple[str, int, tuple[str, ...]]:
    identifier_match = re.search(r'\bid\s+"([^"]*)"\s*;?', text)
    depth_match = re.search(r"\bdepth\s+(\d+)\s*;?", text)
    if not depth_match or int(depth_match.group(1)) < 1:
        raise ValueError(f"{path}:{line}: missing positive depth operation")
    bm_match = re.search(r"\bbm\s+([^;]+);", text)
    expected = tuple(bm_match.group(1).split()) if bm_match else ()
    return (
        identifier_match.group(1) if identifier_match else f"position-{line}",
        int(depth_match.group(1)), expected,
    )


def parse_positions(path: Path) -> list[PositionRecord]:
    """Parse four-field EPD or six-field FEN and validate every board/move."""
    if chess is None:
        raise RuntimeError("suite validation requires python-chess")
    records: list[PositionRecord] = []
    for line_number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        tokens = line.split()
        if len(tokens) < 5:
            raise ValueError(f"{path}:{line_number}: expected FEN/EPD fields and operations")
        fen_count = 4
        operation_start = {"bm", "am", "id", "depth", "ce", "c0", "c1", "san", "eco", "nic", "acd", "acn"}
        if tokens[4].rstrip(";") not in operation_start:
            if len(tokens) < 6:
                raise ValueError(f"{path}:{line_number}: malformed FEN clocks")
            try:
                int(tokens[4].rstrip(";")); int(tokens[5].rstrip(";"))
                fen_count = 6
            except ValueError as error:
                raise ValueError(f"{path}:{line_number}: malformed FEN clocks") from error
        fields = [token.rstrip(";") for token in tokens[:fen_count]]
        if fen_count == 4:
            fen = " ".join((*fields, "0", "1"))
        else:
            fen = " ".join(fields)
            try:
                halfmove, fullmove = int(fields[4].rstrip(";")), int(fields[5].rstrip(";"))
            except ValueError as error:
                raise ValueError(f"{path}:{line_number}: malformed FEN clocks") from error
            if halfmove < 0 or fullmove < 1:
                raise ValueError(f"{path}:{line_number}: malformed FEN clocks")
        spans = list(re.finditer(r"\S+", line))
        operations = line[spans[fen_count - 1].end():].strip()
        if not operations:
            raise ValueError(f"{path}:{line_number}: missing EPD operations")
        identifier, depth, expected = _parse_operations(operations, path, line_number)
        try:
            board = chess.Board(fen)
        except ValueError as error:
            raise ValueError(f"{path}:{line_number}: invalid board: {error}") from error
        if not board.is_valid():
            raise ValueError(f"{path}:{line_number}: invalid board status {board.status()}")
        for move in expected:
            try:
                parsed = board.parse_uci(move)
            except ValueError as error:
                raise ValueError(f"{path}:{line_number}: illegal bm move {move}") from error
            if parsed not in board.legal_moves:
                raise ValueError(f"{path}:{line_number}: illegal bm move {move}")
        records.append(PositionRecord(fen, identifier, depth, expected, line_number))
    if not records:
        raise ValueError(f"{path}: no benchmark positions")
    return records


class UciProcess:
    """A small line protocol reader whose deadlines also cover partial lines."""

    def __init__(self, executable: Path, stderr_file: TextIO):
        self.process = subprocess.Popen(
            [str(executable)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=stderr_file, bufsize=0,
        )
        assert self.process.stdout and self.process.stdin
        os.set_blocking(self.process.stdout.fileno(), False)
        self.buffer = bytearray()
        self.stderr_file = stderr_file
        self.lines: list[str] = []

    def send(self, line: str) -> None:
        assert self.process.stdin
        self.process.stdin.write((line + "\n").encode())
        self.process.stdin.flush()

    def _line(self, deadline: float) -> str:
        while True:
            newline = self.buffer.find(b"\n")
            if newline >= 0:
                raw = bytes(self.buffer[:newline]).rstrip(b"\r")
                del self.buffer[:newline + 1]
                return raw.decode("utf-8", errors="replace")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("timed out waiting for a complete UCI line")
            readable, _, _ = select.select([self.process.stdout], [], [], remaining)
            if not readable:
                raise TimeoutError("timed out waiting for a complete UCI line")
            chunk = os.read(self.process.stdout.fileno(), 65536)
            if not chunk:
                raise RuntimeError(f"engine exited with status {self.process.poll()}")
            self.buffer.extend(chunk)

    def until(self, predicate, timeout: float) -> list[str]:
        deadline = time.monotonic() + timeout
        received = []
        while True:
            line = self._line(deadline)
            received.append(line)
            self.lines.append(line)
            if predicate(line):
                return received

    def close(self) -> str:
        if self.process.poll() is None:
            try:
                self.send("quit")
                self.process.wait(timeout=2)
            except (OSError, subprocess.TimeoutExpired):
                self.process.kill()
                self.process.wait()
        self.stderr_file.flush()
        self.stderr_file.seek(0)
        diagnostics = self.stderr_file.read().decode("utf-8", errors="replace")
        if self.process.stdin: self.process.stdin.close()
        if self.process.stdout: self.process.stdout.close()
        return diagnostics


def _activation(lines: list[str], network: Path) -> dict[str, str]:
    build_type = identity = active = None
    status = None
    for line in lines:
        if is_fallback_record(line):
            raise EvaluatorFallbackError(f"engine reported NNUE runtime fallback: {line}")
        status = parse_evaluator_status(line) or status
        match = _IDENTITY.fullmatch(line)
        if match:
            build_type, identity = match.group(1), match.group(2).lower()
        match = _ACTIVE_NNUE.fullmatch(line)
        if match:
            active = str(Path(match.group(1)).expanduser().resolve())
    requested = str(network.resolve())
    if active != requested:
        raise RuntimeError(f"requested NNUE is not active: requested {requested}, engine reports {active}")
    if not build_type or not identity:
        raise RuntimeError("engine omitted build type or build identity confirmation")
    if status is None or status["backend"] != "nnue":
        raise RuntimeError("engine did not report evaluator_status backend nnue for the requested NNUE")
    return {"build_type": build_type, "build_identity": identity, "active_network": active}


def _verify_runtime_backend(client: UciProcess) -> None:
    """Post-run isready: the live session must still report healthy NNUE."""
    client.send("isready")
    lines = client.until(lambda line: line == "readyok", HANDSHAKE_TIMEOUT)
    status = None
    for line in lines:
        if is_fallback_record(line):
            raise EvaluatorFallbackError(f"engine reported NNUE runtime fallback: {line}")
        status = parse_evaluator_status(line) or status
    if status is None or status["backend"] != "nnue" or status["fallback_evals"] != 0:
        raise EvaluatorFallbackError(f"post-run evaluator status is not healthy NNUE: {status}")


def _search(client: UciProcess, record: PositionRecord) -> tuple[int, int, float, str]:
    client.send(f"position fen {record.fen}")
    start = time.monotonic()
    client.send(f"go depth {record.depth}")
    deadline = start + SEARCH_TIMEOUT
    depth = nodes = 0
    bestmove: str | None = None
    fallback: str | None = None
    while bestmove is None:
        line = client._line(deadline)
        client.lines.append(line)
        if fallback is None and is_fallback_record(line):
            fallback = line
        if line.startswith("info "):
            tokens = line.split()
            for name in ("depth", "nodes"):
                try:
                    value = int(tokens[tokens.index(name) + 1])
                    if value >= 0:
                        if name == "depth": depth = max(depth, value)
                        else: nodes = max(nodes, value)
                except (ValueError, IndexError):
                    pass
        elif line.startswith("bestmove "):
            fields = line.split()
            bestmove = fields[1] if len(fields) > 1 else "0000"
    if fallback is not None:
        raise EvaluatorFallbackError(
            f"{record.identifier}: engine reported NNUE runtime fallback: {fallback}")
    return depth, nodes, (time.monotonic() - start) * 1000, bestmove


def _result_checks(record: PositionRecord, depth: int, nodes: int, move: str) -> tuple[bool, bool, bool | None]:
    complete = depth >= record.depth and nodes > 0
    board = chess.Board(record.fen)
    try:
        legal = board.parse_uci(move) in board.legal_moves
    except ValueError:
        legal = False
    tactical = None if not record.expected else move in record.expected
    return complete, legal, tactical


def _write(path: Path, rows: list[tuple[str, ...]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    stage = path.with_name(f".{path.name}.{os.getpid()}.stage")
    with stage.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(("record_type", "key", "value", "unit", "status", "details"))
        writer.writerows(rows)
    publish_artifacts([(stage, path)])


def run(args: argparse.Namespace, *, invocation: Sequence[str] | None = None) -> int:
    output = Path(args.output).expanduser().resolve(strict=False)
    rows: list[tuple[str, ...]] = []
    failures = 0
    blockers = 0
    evaluator_fallback = False

    def add(kind, key, value, unit="", status="pass", details=""):
        rows.append((str(kind), str(key), str(value), str(unit), str(status), str(details)))

    engine_path = Path(args.engine).expanduser().resolve(strict=False) if args.engine else Path("<missing>")
    network_path = Path(args.network).expanduser().resolve(strict=False) if args.network else Path("<missing>")
    suite_paths = [
        ("tactical", Path(__file__).resolve().parents[2] / "tests/search/tactical_positions.epd"),
        ("benchmark", Path(__file__).resolve().parents[2] / "tools/bench_positions.epd"),
        ("opening", Path(args.positions).expanduser().resolve(strict=False)),
    ]
    add("metadata", "report_format", "nnue-benchmark-tsv-v1", "format")
    add("metadata", "created_utc", datetime.now(timezone.utc).isoformat(), "timestamp")
    add("metadata", "seed", args.seed, "seed")
    add("metadata", "host", f"{platform.platform()} ({platform.machine()})", "host")
    add("metadata", "engine_path", engine_path, "path")
    add("metadata", "network_path", network_path, "path")
    input_paths = {}
    repo = Path(__file__).resolve().parents[2]
    code_paths = [repo / relative for relative in (
        "training/nnue/bench.py", "training/uci_activation.py",
        "training/nnue/network_manifest.py", "training/nnue/format.py",
        "training/nnue/spec.py", "training/artifacts.py", "training/run_record.py",
    )]
    for name, path in (("engine", engine_path), ("network", network_path)):
        try:
            if not path.is_file(): raise OSError("file does not exist")
            digest = sha256(path)
            add("metadata", f"{name}_sha256", digest, "sha256")
            input_paths[name] = path
        except OSError as error:
            add("blocker", f"{name}_path", path, "path", "blocked", str(error)); blockers += 1

    manifest = Path(args.manifest).expanduser().resolve(strict=False) if args.manifest else None
    if manifest is None and network_path != Path("<missing>"):
        sidecars = (network_path.with_suffix(".manifest.json"), Path(str(network_path) + ".manifest.json"))
        manifest = next((sidecar for sidecar in sidecars if sidecar.is_file()), None)
    network_verified = False
    if manifest is not None:
        try:
            verified = verify_network_manifest(network_path, manifest)
            network_verified = True
            add("metadata", "network_manifest_sha256", sha256(manifest), "sha256")
            add("manifest", "verified", "true", "contract")
            input_paths["network_manifest"] = manifest
        except Exception as error:
            add("blocker", "network_manifest", "invalid", "status", "blocked", str(error)); blockers += 1
    else:
        add("blocker", "network_manifest", "missing", "status", "blocked", "candidate manifest is required"); blockers += 1

    suites: dict[str, list[PositionRecord]] = {}
    for name, path in suite_paths:
        try:
            if not path.is_file(): raise OSError("suite file does not exist")
            suite_hash = sha256(path)
            add("metadata", f"suite_{name}_path", path, "path")
            add("metadata", f"suite_{name}_sha256", suite_hash, "sha256")
            suites[name] = parse_positions(path)
        except Exception as error:
            add("blocker", f"suite_{name}", "invalid", "status", "blocked", str(error)); blockers += 1

    helper_raw = args.transition_test
    if not helper_raw and engine_path.is_file():
        helper_raw = str(engine_path.parent / "nnue_transition_test")
    helper = Path(helper_raw).expanduser().resolve(strict=False) if helper_raw else None
    helper_meta: dict[tuple[str, str], tuple[str, str]] = {}
    helper_status = "missing"
    helper_stderr = ""
    if helper is None or not helper.is_file() or not os.access(helper, os.X_OK):
        add("blocker", "transition_helper", "missing", "path", "blocked", str(helper)); blockers += 1
    else:
        add("metadata", "helper_path", helper, "path")
        add("metadata", "helper_sha256", sha256(helper), "sha256")
        with tempfile.TemporaryDirectory(prefix="nnue-bench-") as temp:
            out, err = Path(temp) / "helper.tsv", Path(temp) / "helper.stderr"
            try:
                with out.open("w") as stdout, err.open("w") as stderr:
                    result = subprocess.run([str(helper), str(network_path), "--seed", str(args.seed)],
                                            stdout=stdout, stderr=stderr, timeout=HELPER_TIMEOUT, check=False)
                helper_status = str(result.returncode)
                helper_stderr = err.read_text(errors="replace")
                if helper_stderr.strip():
                    add("diagnostics", "transition_helper_stderr", helper_stderr.strip()[-8000:], "text")
                with out.open(encoding="utf-8") as stream:
                    for row in csv.reader(stream, delimiter="\t"):
                        if not row or row[0] == "record_type": continue
                        if len(row) != 6: raise ValueError("helper emitted malformed TSV row")
                        kind, key, value, unit, status, details = row
                        rows.append(tuple(row)); helper_meta[(kind, key)] = (value, status)
                if result.returncode:
                    raise RuntimeError(f"helper exited {result.returncode}: {helper_stderr[-2000:]}")
            except Exception as error:
                add("blocker", "transition_helper", helper_status, "exit", "blocked", str(error)); blockers += 1

    engine_client = None
    engine_stderr = ""
    all_search_complete = False
    if engine_path.is_file() and network_path.is_file() and suites and network_verified:
        try:
            with tempfile.TemporaryFile(mode="w+b") as stderr_file:
                engine_client = UciProcess(engine_path, stderr_file)
                engine_client.send("uci")
                engine_client.until(lambda line: line == "uciok", HANDSHAKE_TIMEOUT)
                engine_client.send(f"setoption name NNUEFile value {network_path}")
                engine_client.send("setoption name OwnBook value false")
                engine_client.send("isready")
                ready_lines = engine_client.until(lambda line: line == "readyok", HANDSHAKE_TIMEOUT)
                activation = _activation(ready_lines, network_path)
                all_search_complete = True
                add("metadata", "actual_evaluator", "nnue", "evaluator")
                add("metadata", "active_network_path", activation["active_network"], "path")
                add("metadata", "engine_build_type", activation["build_type"], "build")
                add("metadata", "engine_build_identity", activation["build_identity"], "sha256")
                for identity_key, kind in (("build_type", "engine"), ("build_identity", "engine")):
                    expected = helper_meta.get(("metadata", identity_key), ("", ""))[0]
                    actual = activation[identity_key]
                    if not expected or expected != actual:
                        add("blocker", f"{kind}_{identity_key}_agreement", actual, "identity", "blocked",
                            f"helper reports {expected or 'missing'}"); blockers += 1
                if activation["build_type"].lower() not in {"release", "relwithdebinfo"}:
                    add("blocker", "optimized_build", activation["build_type"], "build", "blocked",
                        "performance claims require verified Release or RelWithDebInfo builds"); blockers += 1
                if helper_status != "0": all_search_complete = False
                try:
                    record_config = {
                        "engine": str(engine_path), "network": str(network_path), "seed": args.seed,
                        "engine_build_type": activation["build_type"],
                        "engine_build_identity": activation["build_identity"],
                        "helper_build_type": helper_meta.get(("metadata", "build_type"), (None, ""))[0],
                        "helper_build_identity": helper_meta.get(("metadata", "build_identity"), (None, ""))[0],
                        "handshake_timeout_seconds": HANDSHAKE_TIMEOUT,
                        "search_timeout_seconds": SEARCH_TIMEOUT,
                        "helper_timeout_seconds": HELPER_TIMEOUT,
                        "positions": str(Path(args.positions).resolve()) if args.positions else None,
                    }
                    record = build_run_record(
                        tool="nnue_bench", config=record_config,
                        seed=args.seed, invocation=tuple(invocation) if invocation is not None else ("run",),
                        invocation_source="captured" if invocation is not None else "reconstructed",
                        input_paths={**input_paths, **{f"suite_{n}": p for n, p in suite_paths if p.is_file()}},
                        code_paths=(*code_paths, *((helper,) if helper else ())),
                    )
                    add("metadata", "run_record", __import__("json").dumps(record, sort_keys=True, separators=(",", ":")), "json")
                except Exception as error:
                    add("blocker", "run_record", "failed", "status", "blocked", str(error)); blockers += 1

                engine_usable = True
                for suite_name, records in suites.items():
                    for record in records:
                        key = f"{suite_name}.{record.identifier}"
                        try:
                            depth, nodes, elapsed_ms, move = _search(engine_client, record)
                            complete, legal, tactical = _result_checks(record, depth, nodes, move)
                            if not complete: all_search_complete = False
                            accepted = complete and legal
                            add("search", key, "complete" if accepted else "failed", "status", "pass" if accepted else "fail",
                                f"requested_depth={record.depth};reported_depth={depth};nodes={nodes};bestmove={move};legal={legal}")
                            add("search", f"{key}.nodes", nodes, "nodes", "pass" if complete else "fail")
                            add("search", f"{key}.wall_time_ms", f"{elapsed_ms:.3f}", "ms", "pass" if complete else "fail")
                            add("search", f"{key}.bestmove", move, "uci", "pass" if legal else "fail")
                            if tactical is not None:
                                add("correctness", key, "correct" if tactical else "wrong", "bm", "pass" if tactical else "fail",
                                    f"acceptable={','.join(record.expected)};bestmove={move}")
                                if not tactical: failures += 1
                            if not accepted: failures += 1
                        except EvaluatorFallbackError as error:
                            all_search_complete = False; evaluator_fallback = True; blockers += 1
                            add("blocker", "evaluator_fallback", "contaminated", "status", "blocked", str(error))
                            engine_usable = False
                            break
                        except Exception as error:
                            all_search_complete = False; failures += 1
                            add("search", key, "failed", "status", "fail", str(error))
                            engine_usable = False
                            break
                    if not engine_usable:
                        break
                if engine_usable:
                    try:
                        _verify_runtime_backend(engine_client)
                    except Exception as error:
                        all_search_complete = False; blockers += 1
                        evaluator_fallback = evaluator_fallback or isinstance(error, EvaluatorFallbackError)
                        add("blocker", "evaluator_fallback" if isinstance(error, EvaluatorFallbackError)
                            else "post_run_verification", "contaminated", "status", "blocked", str(error))
                diagnostics = engine_client.close()
                engine_stderr = diagnostics
                engine_client = None
                if diagnostics.strip():
                    add("diagnostics", "engine_stderr", diagnostics.strip()[-8000:], "text")
        except Exception as error:
            blockers += 1; all_search_complete = False
            if isinstance(error, EvaluatorFallbackError):
                evaluator_fallback = True
            add("blocker", "engine_process", "failed", "status", "blocked", str(error))
            if engine_client is not None:
                engine_stderr = engine_client.close(); engine_client = None
            if engine_stderr.strip(): add("diagnostics", "engine_stderr", engine_stderr[-8000:], "text")
    else:
        blockers += 1
        add("blocker", "engine_setup", "skipped", "status", "blocked",
            "missing engine/network, invalid candidate manifest, or no valid suites")

    add("summary", "search_complete", str(all_search_complete).lower(), "bool", "pass" if all_search_complete else "fail")
    add("summary", "tactical_failure_count", failures, "count", "pass" if failures == 0 else "fail")
    add("summary", "evaluator_fallback", str(evaluator_fallback).lower(), "bool", "blocked" if evaluator_fallback else "pass")
    add("summary", "blocker_count", blockers, "count", "pass" if blockers == 0 else "blocked")
    try:
        report_inputs = [path for path in (engine_path, network_path, manifest, helper,
                                            *(path for _, path in suite_paths), *code_paths)
                         if path is not None and path.is_file()]
        if manifest is not None:
            # Checkpoint, dataset/config manifests, membership, labeled sources and
            # dataset files named (transitively) by the candidate manifest.
            report_inputs.extend(transitive_provenance_paths([manifest]))
        try:
            validate_artifact_paths(report_inputs, (output,))
        except ValueError as error:
            # Never redirect the report silently: a colliding request is rejected.
            raise ReportPathRejected(f"report path rejected: {error}") from error
        _write(output, rows)
        print(f"NNUE benchmark report: {output}")
    except ReportPathRejected as error:
        print(f"benchmark report REJECTED, nothing written: {error}", file=sys.stderr)
        return 1
    except Exception as error:
        print(f"unable to publish benchmark TSV {output}: {error}", file=sys.stderr)
        return 1
    return 1 if blockers or failures or not all_search_complete else 0


def main(argv: list[str] | None = None) -> int:
    global HANDSHAKE_TIMEOUT, SEARCH_TIMEOUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", default="")
    parser.add_argument("--network", default="")
    parser.add_argument("--positions", default="")
    parser.add_argument("--output", default="")
    parser.add_argument("--transition-test", default="")
    parser.add_argument("--manifest", default="")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--handshake-timeout", type=float, default=HANDSHAKE_TIMEOUT)
    parser.add_argument("--search-timeout", type=float, default=SEARCH_TIMEOUT)
    args = parser.parse_args(argv)
    if not args.output:
        args.output = str(Path(__file__).resolve().parents[2] / "build/nnue-bench-results.tsv")
    for name in ("handshake-timeout", "search-timeout"):
        value = getattr(args, name.replace("-", "_"))
        if not math.isfinite(value) or value <= 0:
            parser.error(f"--{name} must be finite and positive")
    HANDSHAKE_TIMEOUT = args.handshake_timeout
    SEARCH_TIMEOUT = args.search_timeout
    return run(args, invocation=tuple(sys.argv if argv is None else argv))


if __name__ == "__main__":
    raise SystemExit(main())
