"""Keep only quiet positions from labeled-position shards.

A static evaluator cannot score tactics, so training on positions that are
mid-tactic teaches it noise. This filter drops a record when the side to move
is in check, when the teacher's best move is a capture (en passant included),
or when the record has no teacher best move (a game-over position). The
check is computed from the FEN, not from the record's ``in_check`` field.

Each output shard keeps the labeled-JSONL schema and its input manifest's
provenance, so it passes the ``training.nnue.manifest`` handoff unchanged.
The output manifest adds a ``quiet_filter`` block with the policy, the parent
shard and manifest hashes, and the per-reason drop counts. Completed output
shards are skipped, so rerunning the same command resumes.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import multiprocessing
import sys
from collections import Counter
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import chess  # noqa: E402

from training.position_shards import sha256_file, shard_complete, write_shard  # noqa: E402


QUIET_POLICY = "drop_in_check_capture_best_move_or_no_best_move_v1"
DROP_REASONS = ("in_check", "capture_best_move", "no_best_move")


def drop_reason(record: dict[str, object]) -> str | None:
    """Return why ``record`` is not quiet, or ``None`` to keep it."""
    if "teacher_best_move" not in record:
        raise ValueError("quiet filter requires the teacher_best_move field")
    board = chess.Board(record["fen"])
    if board.is_check():
        return "in_check"
    best = record["teacher_best_move"]
    if best is None:
        return "no_best_move"
    move = chess.Move.from_uci(best)
    if not board.is_legal(move):
        raise ValueError(f"teacher_best_move {best} is illegal in {record['fen']}")
    return "capture_best_move" if board.is_capture(move) else None


def _source_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def filter_shard(
    data_path: Path, manifest_path: Path, output_data: Path, output_manifest: Path,
) -> dict[str, object]:
    """Write the quiet subset of one shard and return its ``quiet_filter`` block."""
    data_path, manifest_path = Path(data_path), Path(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    input_sha256 = sha256_file(data_path)
    if manifest.get("output_sha256") != input_sha256:
        raise ValueError(f"{data_path}: checksum does not match {manifest_path}")
    dropped: Counter[str] = Counter({reason: 0 for reason in DROP_REASONS})
    block: dict[str, object] = {
        "policy": QUIET_POLICY,
        "filter_source_sha256": _source_sha256(),
        "input_path": data_path.name,
        "input_sha256": input_sha256,
        "input_manifest_sha256": sha256_file(manifest_path),
    }

    def kept():
        input_count = kept_count = 0
        with gzip.open(data_path, "rb") as handle:
            for line_number, line in enumerate(handle, 1):
                if not line.strip():
                    continue
                record = json.loads(line)
                input_count += 1
                try:
                    reason = drop_reason(record)
                except (KeyError, ValueError) as error:
                    raise ValueError(f"{data_path}:{line_number}: {error}") from error
                if reason is None:
                    kept_count += 1
                    yield record
                else:
                    dropped[reason] += 1
        # Raising here makes write_shard discard its staged files.
        if input_count != manifest.get("record_count"):
            raise ValueError(f"{data_path}: record count does not match {manifest_path}")
        # write_shard copies the manifest after consuming the records, so it
        # sees these final counts.
        block.update(input_record_count=input_count, kept=kept_count,
                     dropped=dict(sorted(dropped.items())))

    write_shard(kept(), output_data, output_manifest, {**manifest, "quiet_filter": block})
    return block


def _input_shards(input_dir: Path) -> list[tuple[Path, Path]]:
    shards = []
    for manifest_path in sorted(Path(input_dir).glob("*.manifest.json")):
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        data_path = manifest_path.with_name(str(manifest.get("output_path")))
        if data_path.is_file():
            shards.append((data_path, manifest_path))
    return shards


def _run_one(job: tuple[Path, Path, Path, Path]) -> tuple[str, dict[str, object] | None]:
    data_path, manifest_path, output_data, output_manifest = job
    if shard_complete(output_data, output_manifest):
        return data_path.name, None
    return data_path.name, filter_shard(data_path, manifest_path, output_data, output_manifest)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("input_dir", type=Path, help="directory of labeled shards and manifests")
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--workers", type=int, default=max(1, (multiprocessing.cpu_count() or 2) - 1))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.input_dir.resolve() == args.output_dir.resolve():
        print("quiet filter failed: input and output directories must differ", file=sys.stderr)
        return 1
    jobs = [
        (data, manifest, args.output_dir / data.name, args.output_dir / manifest.name)
        for data, manifest in _input_shards(args.input_dir)
    ]
    if not jobs:
        print(f"quiet filter failed: no complete shards in {args.input_dir}", file=sys.stderr)
        return 1
    totals: Counter[str] = Counter()
    try:
        with multiprocessing.Pool(max(1, args.workers)) as pool:
            for name, block in pool.imap_unordered(_run_one, jobs):
                if block is None:
                    print(f"{name}: already filtered", file=sys.stderr)
                    continue
                totals["input"] += block["input_record_count"]
                totals["kept"] += block["kept"]
                totals.update(block["dropped"])
                print(f"{name}: kept {block['kept']}/{block['input_record_count']} "
                      f"dropped {block['dropped']}", file=sys.stderr)
    except (OSError, ValueError) as error:
        print(f"quiet filter failed: {error}", file=sys.stderr)
        return 1
    print(json.dumps(dict(totals), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
