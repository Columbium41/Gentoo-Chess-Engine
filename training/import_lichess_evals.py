"""Import a seeded sample of the Lichess evaluation database as labeled shards.

The database (https://database.lichess.org/#evals, CC0) is a zstd-compressed
JSONL file with one position per line. Each line has a FEN without move
clocks and one or more Stockfish analyses. This importer streams the input
(a URL is fetched with ``curl`` and decompressed with ``zstd``, so the full
archive never needs disk space), keeps a deterministic hash sample of FENs,
and writes gzip labeled-JSONL shards that pass the ``training.nnue.manifest``
handoff.

Label policy: use the deepest analysis (ties broken by more nodes) and its
first principal variation. Lichess scores are from White's point of view and
are converted to the side to move. Mate scores map to +/-30000 cp and targets
of +/-1, as in ``training.teacher``. The FEN has no clocks, so the halfmove
clock is 0, the move number is 1, and ``ply`` is 0 (``ply_known`` is false).
That makes ``phase`` material-based only: non-endgame positions read as
"opening". Records use source 4 and one ``game_id`` per position, because the
database has no game identity.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import itertools
import json
import multiprocessing
import struct
import subprocess
import sys
import time
from collections import Counter, deque
from collections.abc import Iterator
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.nnue.sample_positions import _phase, zobrist_key  # noqa: E402
from training.position_shards import (  # noqa: E402
    label_transform,
    score_contract,
    sha256_file,
    shard_complete,
    shard_paths,
    write_shard,
)
from training.selfplay import _board_fen  # noqa: E402
from training.teacher import MATE_SCORE_CP, TARGET_TEMPERATURE_CP, normalise_score  # noqa: E402


IMPORTER_VERSION = 1
LICHESS_EVAL_SOURCE = 4
LABEL_SOURCE = "lichess_eval_db"
SHARD_PREFIX = "lichess"
DEFAULT_URL = "https://database.lichess.org/lichess_db_eval.jsonl.zst"
_FEN_PREFIX = b'{"fen":"'
_BATCH_LINES = 2000


def sample_threshold(rate: float) -> int:
    if not 0.0 < rate <= 1.0:
        raise ValueError("sample rate must be in (0, 1]")
    return min(1 << 64, int(rate * (1 << 64)))


def fen_selected(fen: bytes, seed: int, threshold: int) -> bool:
    """Keep a FEN when its seeded 64-bit hash falls under the rate threshold."""
    digest = hashlib.blake2b(fen, digest_size=8, key=struct.pack("<q", seed)).digest()
    return int.from_bytes(digest, "little") < threshold


def _line_fen(line: bytes) -> bytes | None:
    if line.startswith(_FEN_PREFIX):
        end = line.find(b'"', len(_FEN_PREFIX))
        if end > 0:
            return line[len(_FEN_PREFIX):end]
    try:
        value = json.loads(line)
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    fen = value.get("fen") if isinstance(value, dict) else None
    return fen.encode() if isinstance(fen, str) else None


def convert_line(line: bytes, min_depth: int, target_scale: float
                 ) -> tuple[dict[str, object] | None, str]:
    """Convert one database line to a labeled record, or return a reject reason."""
    import chess

    try:
        value = json.loads(line)
        fen = value["fen"]
        analyses = value["evals"]
        best = max(analyses, key=lambda item: (item["depth"], item.get("knodes", 0)))
        depth = int(best["depth"])
        pv = best["pvs"][0]
    except (UnicodeDecodeError, json.JSONDecodeError, KeyError, IndexError,
            TypeError, ValueError):
        return None, "malformed"
    if depth < min_depth:
        return None, "shallow"
    try:
        board = chess.Board(f"{fen} 0 1")
    except ValueError:
        return None, "invalid_fen"
    if not board.is_valid():
        return None, "invalid_fen"
    if board.is_game_over():
        return None, "terminal"

    stm = 1 if board.turn == chess.WHITE else -1
    if "mate" in pv:
        mate = int(pv["mate"]) * stm
        if mate == 0:
            return None, "malformed"
        kind, raw, score_cp = "mate", mate, MATE_SCORE_CP if mate > 0 else -MATE_SCORE_CP
        target = 1.0 if mate > 0 else -1.0
    elif "cp" in pv:
        score_cp = int(pv["cp"]) * stm
        if abs(score_cp) >= MATE_SCORE_CP:
            return None, "score_out_of_range"
        kind, raw, target = "cp", score_cp, normalise_score(score_cp)
    else:
        return None, "malformed"

    best_move = None
    line_moves = str(pv.get("line", "")).split()
    if line_moves:
        try:
            move = board.parse_uci(line_moves[0])
        except ValueError:
            return None, "illegal_pv"
        if move not in board.legal_moves:
            return None, "illegal_pv"
        best_move = move.uci()

    key = zobrist_key(board)
    return {
        "fen": _board_fen(board),
        "game_id": f"lichess-eval-{key:016x}",
        "ply": 0,
        "ply_known": False,
        "phase": _phase(board, 0),
        "source": LICHESS_EVAL_SOURCE,
        "zobrist": key,
        "in_check": board.is_check(),
        "teacher_score_cp": score_cp,
        "target": target,
        "target_scale": target_scale,
        "teacher_depth": depth,
        "teacher_knodes": best.get("knodes"),
        "teacher_score": {"kind": kind, "value": raw},
        "teacher_best_move": best_move,
    }, "kept"


def _convert_batch(job: tuple[list[bytes], int, float]
                   ) -> tuple[list[dict[str, object]], Counter[str]]:
    lines, min_depth, target_scale = job
    records: list[dict[str, object]] = []
    reasons: Counter[str] = Counter()
    for line in lines:
        record, reason = convert_line(line, min_depth, target_scale)
        reasons[reason] += 1
        if record is not None:
            records.append(record)
    return records, reasons


class _Input:
    """Stream decompressed lines from a URL, a .zst file, or plain JSONL."""

    def __init__(self, source: str):
        self.source = source
        self.processes: list[subprocess.Popen[bytes]] = []
        if source.startswith(("https://", "http://")):
            fetch = subprocess.Popen(["curl", "-sSfL", source], stdout=subprocess.PIPE)
            self.processes.append(fetch)
            self.processes.append(
                subprocess.Popen(["zstd", "-dcq"], stdin=fetch.stdout, stdout=subprocess.PIPE)
            )
            fetch.stdout.close()
            self.stream = self.processes[-1].stdout
        elif source.endswith(".zst"):
            self.processes.append(
                subprocess.Popen(["zstd", "-dcq", source], stdout=subprocess.PIPE)
            )
            self.stream = self.processes[-1].stdout
        else:
            self.stream = open(source, "rb")

    def finish(self) -> None:
        """Raise unless every input process ran to completion successfully."""
        self.stream.close()
        codes = [(process.args[0], process.wait()) for process in self.processes]
        failures = [f"{name} exited {code}" for name, code in codes if code != 0]
        if failures:
            raise RuntimeError("input stream incomplete: " + ", ".join(failures))

    def abort(self) -> None:
        for process in self.processes:
            if process.poll() is None:
                process.kill()
            process.wait()
        self.stream.close()


def _identity(source: str) -> dict[str, object]:
    if source.startswith(("https://", "http://")):
        identity: dict[str, object] = {"url": source}
        try:
            headers = subprocess.run(["curl", "-sSfLI", source], capture_output=True,
                                     text=True, timeout=60, check=True).stdout
        except (OSError, subprocess.SubprocessError):
            return identity
        for line in headers.splitlines():
            name, _, value = line.partition(":")
            if name.strip().lower() in {"content-length", "last-modified", "etag"}:
                identity[name.strip().lower()] = value.strip()
        return identity
    return {"path": str(Path(source).resolve()), "sha256": sha256_file(Path(source))}


def _existing_shards(output_dir: Path, input_identity, import_config, seen: set[int]):
    """Verify complete shards ``0..k-1`` and return them with the last record's key."""
    shards: list[dict[str, object]] = []
    last = None
    for index in itertools.count():
        data_path, manifest_path = shard_paths(output_dir, SHARD_PREFIX, index)
        if not shard_complete(data_path, manifest_path):
            break
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("input") != input_identity:
            raise ValueError(f"{manifest_path.name}: input differs from the current source")
        if manifest.get("import_config") != import_config:
            raise ValueError(f"{manifest_path.name}: import configuration differs")
        if sha256_file(data_path) != manifest.get("output_sha256"):
            raise ValueError(f"{data_path.name}: checksum does not match its manifest")
        count = 0
        with gzip.open(data_path, "rb") as handle:
            for line in handle:
                record = json.loads(line)
                if record["zobrist"] in seen:
                    raise ValueError(f"{data_path.name}: duplicate position across shards")
                seen.add(record["zobrist"])
                last = record
                count += 1
        if count != manifest.get("record_count"):
            raise ValueError(f"{data_path.name}: record count does not match its manifest")
        shards.append({"index": index, "path": data_path.name,
                       "manifest": manifest_path.name, "record_count": count})
    if not shards:
        raise ValueError(f"nothing to resume: no complete shards in {output_dir}")
    if any(output_dir.glob(f"{SHARD_PREFIX}-{len(shards):05d}*")):
        raise ValueError(f"shard {len(shards)} is incomplete; remove it before resuming")
    return shards, (" ".join(last["fen"].split()[:2]), last["zobrist"])


def _is_resume_line(fen: bytes, target: tuple[str, int]) -> bool:
    """Match the last kept record cheaply by placement and side, then by Zobrist key."""
    placement, key = target
    if " ".join(fen.decode(errors="replace").split()[:2]) != placement:
        return False
    import chess

    try:
        return zobrist_key(chess.Board(f"{fen.decode()} 0 1")) == key
    except ValueError:
        return False


def import_evals(source: str, output_dir: Path, *, sample_rate: float, seed: int,
                 shard_size: int, min_depth: int, workers: int,
                 max_records: int | None = None, output_scale: float = 100.0,
                 resume: bool = False, progress=sys.stderr) -> dict[str, object]:
    """Stream ``source`` into shards and write ``lichess-summary.json``.

    With ``resume``, the complete shards already in ``output_dir`` are
    verified and kept: their input identity and import configuration must
    match this run, and their positions seed deduplication. The input is read
    again from the start, but lines are skipped without conversion up to and
    including the line that produced the last kept record; new shards
    continue the numbering.
    """
    if shard_size < 1 or min_depth < 1 or workers < 1:
        raise ValueError("shard_size, min_depth, and workers must be positive")
    if max_records is not None and max_records < 1:
        raise ValueError("max_records must be positive")
    threshold = sample_threshold(sample_rate)
    target_scale = 1.0 / output_scale
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output_dir / "lichess-summary.json"
    summary_path.unlink(missing_ok=True)
    input_identity = _identity(source)
    here = Path(__file__).resolve()
    import_config = {
        "sample_rate": sample_rate,
        "sample_hash": "blake2b-64(fen_without_clocks, key=int64_le(seed)) < rate * 2^64",
        "seed": seed,
        "shard_size": shard_size,
        "min_depth": min_depth,
        "max_records": max_records,
        "analysis_choice": "max(depth, knodes), first pv",
        "score_perspective_in_source": "white",
        "dedupe": "first_occurrence_by_zobrist_across_run",
        "output_scale": output_scale,
    }
    provenance = {
        "generator": {"name": "import_lichess_evals", "version": IMPORTER_VERSION},
        "input": input_identity,
        "import_config": import_config,
        "teacher": {
            "path": None,
            "resolved_path": None,
            "sha256": None,
            "identity": {"name": "Stockfish (Lichess cloud evaluation, mixed versions)",
                         "author": "lichess.org"},
            "supported_options": [],
            "effective_options": {},
        },
        "label_config": {
            "label_source": LABEL_SOURCE,
            "depth_policy": "variable_at_least_min_depth",
            "min_depth": min_depth,
            "output_scale": output_scale,
            "target_scale": target_scale,
            "temperature_cp": TARGET_TEMPERATURE_CP,
            "mate_score_cp": MATE_SCORE_CP,
            "terminal_policy": "game_over_positions_rejected",
        },
        "parser": {
            "version": IMPORTER_VERSION,
            "teacher_source_sha256": sha256_file(here.with_name("teacher.py")),
            "labeler_source_sha256": sha256_file(here),
        },
        "score_contract": score_contract(target_scale),
        "label_transform": label_transform(target_scale),
    }

    counters: Counter[str] = Counter()
    seen: set[int] = set()
    shards: list[dict[str, object]] = []
    resume_target = None
    if resume:
        shards, resume_target = _existing_shards(output_dir, input_identity, import_config,
                                                 seen)
        if max_records is not None and len(seen) >= max_records:
            raise ValueError("existing shards already reach max_records")
        print(f"resuming after {len(shards)} shards ({len(seen)} positions)",
              file=progress, flush=True)
    started = time.monotonic()
    stream = _Input(source)

    def batches() -> Iterator[tuple[list[bytes], int, float]]:
        batch: list[bytes] = []
        skipping = resume_target is not None
        for line in stream.stream:
            counters["lines"] += 1
            if skipping:
                counters["resume_skipped_lines"] += 1
                fen = _line_fen(line)
                if (fen is not None and fen_selected(fen, seed, threshold)
                        and _is_resume_line(fen, resume_target)):
                    skipping = False
                    print(f"resume point found after {counters['lines']} lines",
                          file=progress, flush=True)
                continue
            fen = _line_fen(line)
            if fen is None:
                counters["unparsed_lines"] += 1
                continue
            if not fen_selected(fen, seed, threshold):
                continue
            batch.append(line)
            if len(batch) == _BATCH_LINES:
                yield batch, min_depth, target_scale
                batch = []
        if batch:
            yield batch, min_depth, target_scale
        if skipping:
            raise ValueError("resume point not found: the input does not contain the "
                             "last kept record")

    def converted_batches(pool) -> Iterator[tuple[list[dict[str, object]], Counter[str]]]:
        # Bounded, ordered window: Pool.imap would read the whole input eagerly.
        pending: deque = deque()
        for job in batches():
            pending.append(pool.apply_async(_convert_batch, (job,)))
            if len(pending) >= 4 * workers:
                yield pending.popleft().get()
        while pending:
            yield pending.popleft().get()

    def records(pool) -> Iterator[dict[str, object]]:
        written = len(seen)
        for converted, reasons in converted_batches(pool):
            counters.update(reasons)
            for record in converted:
                if record["zobrist"] in seen:
                    counters["duplicate"] += 1
                    continue
                seen.add(record["zobrist"])
                yield record
                written += 1
                if max_records is not None and written >= max_records:
                    return

    shards_before_run = list(shards)
    truncated = False
    try:
        with multiprocessing.get_context("spawn").Pool(workers) as pool:
            iterator = records(pool)
            for index in itertools.count(len(shards)):
                first = next(iterator, None)
                if first is None:
                    break
                data_path, manifest_path = shard_paths(output_dir, SHARD_PREFIX, index)
                manifest = dict(provenance, shard_index=index)
                count = write_shard(
                    itertools.chain([first], itertools.islice(iterator, shard_size - 1)),
                    data_path, manifest_path, manifest,
                )
                shards.append({"index": index, "path": data_path.name,
                               "manifest": manifest_path.name, "record_count": count})
                elapsed = time.monotonic() - started
                print(f"shard {index:05d}: {count} positions | {counters['lines']} lines read, "
                      f"{counters['lines'] / elapsed:.0f} lines/s", file=progress, flush=True)
            truncated = max_records is not None and sum(s["record_count"] for s in shards) >= max_records
        if truncated:
            stream.abort()
        else:
            stream.finish()
    except BaseException:
        stream.abort()
        raise

    summary = {
        "generator": provenance["generator"],
        "input": input_identity,
        "import_config": import_config,
        "complete_input_read": not truncated,
        "counts": dict(sorted(counters.items())),
        "resumed_from_shards": len(shards_before_run) if resume else None,
        "record_count": sum(shard["record_count"] for shard in shards),
        "shards": shards,
        "elapsed_seconds": round(time.monotonic() - started, 3),
    }
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n",
                            encoding="utf-8")
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source", nargs="?", default=DEFAULT_URL,
                        help="URL, .jsonl.zst file, or plain JSONL file (default: Lichess URL)")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sample-rate", type=float, required=True,
                        help="fraction of database positions to keep, in (0, 1]")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--shard-size", type=int, default=1_000_000)
    parser.add_argument("--min-depth", type=int, default=16)
    parser.add_argument("--workers", type=int, default=max(1, (multiprocessing.cpu_count() or 2) - 2))
    parser.add_argument("--max-records", type=int)
    parser.add_argument("--output-scale", type=float, default=100.0)
    parser.add_argument("--resume", action="store_true",
                        help="keep complete shards in --output-dir and continue after them")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        summary = import_evals(
            args.source, args.output_dir, sample_rate=args.sample_rate, seed=args.seed,
            shard_size=args.shard_size, min_depth=args.min_depth, workers=args.workers,
            max_records=args.max_records, output_scale=args.output_scale,
            resume=args.resume,
        )
    except (OSError, RuntimeError, ValueError) as error:
        print(f"lichess import failed: {error}", file=sys.stderr)
        return 1
    print(f"imported {summary['record_count']} positions in {len(summary['shards'])} shards")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["LICHESS_EVAL_SOURCE", "convert_line", "fen_selected", "import_evals", "main"]
