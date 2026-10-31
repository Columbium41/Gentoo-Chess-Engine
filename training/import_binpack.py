"""Convert Stockfish binpack training data into a packed NNUE dataset.

Training data: Stockfish developers, official-stockfish/master-binpacks on
Hugging Face, ODbL 1.0 (https://huggingface.co/datasets/official-stockfish/master-binpacks).

The decoding runs in the C++ helper ``binpack_convert`` (built by CMake from
``tools/binpack/``, a clean-room reader written from the format description
in nodchip/Stockfish ``docs/binpack.md`` and the MIT-licensed reference
https://github.com/Sopel97/nnue_data_compress). The helper decodes every
position of the selected chunks with the engine's own move generation,
applies the filters and the sampling below, deduplicates by Zobrist key
(first occurrence in file order wins; ``--exclude-packed`` also drops keys
already in other packed datasets), and writes the ``training.nnue.packed``
columns. This module then assigns the per-game split and publishes the
directory with a ``packed.manifest.json`` that ``PackedDataset`` and
``training.nnue.train_packed`` accept unchanged.

Filters (defaults match ``training.filter_quiet`` plus two binpack-specific
skips): drop positions whose side to move is in check, drop positions whose
recorded move is a capture (en passant included; the binpack move is the
move the data generator played, which stands in for the teacher best move),
drop game plies below ``--min-ply`` (16: the UHO book exits at ply 16, so
book positions carry no search label worth learning), and drop
``|score| > --max-abs-score`` internal units (10000: removes mate and
"no score" values, which ``training.teacher`` would otherwise map to +/-1).

Labels: binpack scores are Stockfish internal units from the side to move.
``score_cp = internal * 100 / --internal-per-pawn`` (default 328) and
``target = tanh(score_cp / 800)``, the ``training.teacher`` transform. The
game result is stored from the side to move and goes to the ``result``
column unchanged. Rows use source 5.

Split: binpack chains carry no game id, so a game is a run of chains whose
ply keeps increasing and whose result (from White) stays the same; its id is
the file offset of its first stem. A game goes to validation when
``blake2b(seed, "<label>:<offset>")`` falls below the fraction, as in
``training.nnue.packed``.

``--compact`` writes a compact dataset (``training.nnue.compact``: one
28-byte row per position, train rows first, no Zobrist column) with the same
rows, split and dedupe. It runs the helper twice: the first pass writes
(key, candidate) records into ``--dedupe-buckets`` files by key, sorts each
bucket and marks later duplicates in a bitmap, so memory stays bounded for a
billion rows; this module then splits the games, and the second pass writes
the surviving rows. The result equals the single-pass first-occurrence
dedupe. By default the second pass also pre-shuffles the train rows
(``--shuffle-seed``, ``compact.SHUFFLE_RULE``) through ``--shuffle-buckets``
temp files, so that training can read them in sequential chunks;
``--no-shuffle`` keeps file order. ``--exclude-packed`` needs version-1 datasets (it reads their
``zobrist.npy``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from training.nnue.compact import (COMPACT_VERSION, DEFAULT_SHUFFLE_BUCKETS,  # noqa: E402
                                   decode_rows, publish_compact, train_order_record)
from training.nnue.packed import MANIFEST_NAME, _split_key, publish_packed  # noqa: E402
from training.nnue.dataset import DATASET_FEATURE_LAYOUT_ID  # noqa: E402
from training.position_shards import sha256_file  # noqa: E402
from training.teacher import score_contract  # noqa: E402


IMPORTER_VERSION = 1
BINPACK_SOURCE = 5
LABEL_SOURCE = "stockfish_binpack"
TARGET_SCALE = 0.01  # same runtime-unit scale as the other packed datasets
DEFAULT_INTERNAL_PER_PAWN = 328.0
DEFAULT_MIN_PLY = 16
DEFAULT_MAX_ABS_SCORE = 10000
DATASET_URL = "https://huggingface.co/datasets/official-stockfish/master-binpacks"
ATTRIBUTION = ("Training data: Stockfish developers, official-stockfish/master-binpacks "
               "on Hugging Face, ODbL 1.0")
LICENSE = {"name": "Open Database License (ODbL) v1.0",
           "url": "https://opendatacommons.org/licenses/odbl/1-0/"}
QUIET_POLICY = "binpack_drop_in_check_capture_move_early_ply_score_cap_v1"
DEFAULT_DEDUPE_BUCKETS = 128
_REPO = Path(__file__).resolve().parents[1]
_CONVERTER_SOURCES = ("tools/binpack/binpack.hpp", "tools/binpack/binpack.cpp",
                      "tools/binpack/binpack_convert.cpp")


def default_converter() -> Path:
    return Path(os.environ.get("BINPACK_CONVERT", _REPO / "build" / "binpack_convert"))


def binpack_contract(internal_per_pawn: float) -> dict[str, object]:
    contract = score_contract(TARGET_SCALE)
    contract.update(raw_units="stockfish_internal_units",
                    uci_cp_conversion=f"score_cp = internal * 100 / {internal_per_pawn:g}")
    return contract


def _game_split(games: np.ndarray, label: str, seed: int, fraction: float) -> np.ndarray:
    """Per-row validation flag from the game-offset column (nondecreasing)."""
    if len(games) and (np.diff(games.astype(np.int64)) < 0).any():
        raise ValueError("game offsets must be nondecreasing in file order")
    starts = np.flatnonzero(np.r_[True, games[1:] != games[:-1]]) if len(games) else \
        np.zeros(0, dtype=np.int64)
    threshold = int(fraction * (1 << 64))
    flags = np.fromiter((_split_key(seed, f"{label}:{int(offset)}") < threshold
                         for offset in games[starts]), dtype=bool, count=len(starts))
    lengths = np.diff(np.r_[starts, len(games)])
    return np.repeat(flags, lengths)


def _game_flags(offsets: np.ndarray, label: str, seed: int, fraction: float) -> np.ndarray:
    """Per-game validation flag (uint8) from first-stem offsets, as in ``_game_split``."""
    threshold = int(fraction * (1 << 64))
    return np.fromiter((_split_key(seed, f"{label}:{int(offset)}") < threshold
                        for offset in offsets), dtype=np.uint8, count=len(offsets))


def _label_stats(directory: Path, internal_per_pawn: float) -> dict[str, object]:
    # A strided sample of at most ~10M rows keeps this cheap on large imports.
    rows = len(np.load(directory / "target.npy", mmap_mode="r"))
    step = max(1, rows // 10_000_000)
    target = np.load(directory / "target.npy", mmap_mode="r")[::step]
    result = np.load(directory / "result.npy", mmap_mode="r")[::step]
    return _label_summary(target, result, internal_per_pawn)


def _compact_label_stats(path: Path, internal_per_pawn: float) -> dict[str, object]:
    # 100 evenly spaced blocks of contiguous rows (at most ~10M rows): a
    # strided sample would touch every page of a file far larger than memory.
    rows = np.load(path, mmap_mode="r")
    block = max(1, min(len(rows), 10_000_000) // 100)
    starts = np.unique(np.linspace(0, max(0, len(rows) - block), 100).astype(np.int64))
    sample = np.concatenate([np.asarray(rows[start:start + block]) for start in starts])
    columns = decode_rows(sample, ("target", "result"))
    return _label_summary(columns["target"], columns["result"], internal_per_pawn)


def _label_summary(target, result, internal_per_pawn: float) -> dict[str, object]:
    internal = np.arctanh(np.clip(np.asarray(target, dtype=np.float64), -0.9999999, 0.9999999)) \
        * 800.0 * internal_per_pawn / 100.0
    percentiles = (1, 5, 25, 50, 75, 95, 99)
    values, counts = np.unique(np.asarray(result), return_counts=True)
    return {
        "sampled_rows": int(len(target)),
        "target_mean": round(float(np.mean(target)), 6),
        "target_std": round(float(np.std(target)), 6),
        "target_abs_mean": round(float(np.mean(np.abs(target))), 6),
        "internal_score_percentiles": {str(p): round(float(v), 1) for p, v in
                                       zip(percentiles, np.percentile(internal, percentiles))},
        "results": {str(int(v)): int(c) for v, c in zip(values, counts)},
    }


def import_binpack(source: Path, output: Path, *, converter: Path | None = None,
                   max_positions: int | None = None, sample_rate: float = 1.0, seed: int = 0,
                   min_ply: int = DEFAULT_MIN_PLY, max_abs_score: int = DEFAULT_MAX_ABS_SCORE,
                   keep_in_check: bool = False, keep_capture_moves: bool = False,
                   internal_per_pawn: float = DEFAULT_INTERNAL_PER_PAWN,
                   start_byte: int = 0, end_byte: int | None = None,
                   validation_fraction: float = 0.02, split_seed: int = 0,
                   exclude_packed=(), allow_corrupt_chunks: bool = False,
                   compact: bool = False, dedupe_buckets: int = DEFAULT_DEDUPE_BUCKETS,
                   shuffle_seed: int | None = 0,
                   shuffle_buckets: int = DEFAULT_SHUFFLE_BUCKETS,
                   log=None) -> dict[str, object]:
    """Convert ``source`` and publish a packed dataset at ``output``."""
    source, output = Path(source), Path(output)
    converter = Path(converter) if converter is not None else default_converter()
    log = log or (lambda line: None)
    if output.exists():
        raise ValueError(f"{output} already exists")
    if not source.is_file():
        raise ValueError(f"{source} is not a file")
    if not converter.is_file():
        raise ValueError(f"converter {converter} not found; build the binpack_convert target "
                         "or set BINPACK_CONVERT")
    if not 0.0 < sample_rate <= 1.0:
        raise ValueError("sample_rate must be in (0, 1]")
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be in (0, 1)")
    if max_positions is not None and max_positions < 1:
        raise ValueError("max_positions must be positive")
    if not internal_per_pawn > 0:
        raise ValueError("internal_per_pawn must be positive")
    if not 1 <= dedupe_buckets <= 4096:
        raise ValueError("dedupe_buckets must be in [1, 4096]")
    if not (1 <= shuffle_buckets <= 4096 and shuffle_buckets & (shuffle_buckets - 1) == 0):
        raise ValueError("shuffle_buckets must be a power of two in [1, 4096]")
    if shuffle_seed is not None and shuffle_seed < 0:
        raise ValueError("shuffle_seed must be non-negative")
    exclude_keys = [Path(directory) / "zobrist.npy" for directory in exclude_packed]
    for path in exclude_keys:
        if not path.is_file():
            manifest_path = path.parent / MANIFEST_NAME
            if (manifest_path.is_file() and json.loads(manifest_path.read_text(
                    encoding="utf-8")).get("manifest_version") == COMPACT_VERSION):
                raise ValueError(f"{path.parent} is a compact dataset, which stores no Zobrist "
                                 "keys; --exclude-packed needs a version-1 packed dataset")
            raise ValueError(f"{path} not found")

    staging = output.with_name(f".{output.name}.staging")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    label = source.name.split(".")[0]

    def run(extra_arguments):
        command = [str(converter), "--input", str(source),
                   "--sample-rate", repr(sample_rate), "--seed", str(seed),
                   "--min-ply", str(min_ply), "--max-abs-score", str(max_abs_score),
                   "--internal-per-pawn", repr(internal_per_pawn),
                   "--source", str(BINPACK_SOURCE), "--start-byte", str(start_byte)]
        if end_byte is not None:
            command += ["--end-byte", str(end_byte)]
        if keep_in_check:
            command.append("--keep-in-check")
        if keep_capture_moves:
            command.append("--keep-capture-moves")
        for path in exclude_keys:
            command += ["--exclude-keys", str(path)]
        command += extra_arguments
        log("running " + " ".join(command))
        started = time.monotonic()
        completed = subprocess.run(command, stdout=subprocess.PIPE, text=True, check=False)
        if completed.returncode != 0:
            raise RuntimeError(f"binpack_convert exited {completed.returncode}")
        summary = json.loads(completed.stdout)
        log(f"decoded {summary['decoded']} positions, wrote {summary['written']} in "
            f"{time.monotonic() - started:.1f} s")
        if summary["chunks_corrupt"] and not allow_corrupt_chunks:
            raise ValueError(f"{summary['chunks_corrupt']} corrupt chunks "
                             "(rerun with --allow-corrupt-chunks to keep the rest)")
        return summary

    limit = [] if max_positions is None else ["--max-positions", str(max_positions)]
    try:
        dedupe_summary = None
        if compact:
            # Pass 1 marks duplicates and lists the games; the split flags
            # are computed here; pass 2 writes the rows.
            work = staging / "work"
            dedupe_summary = run(["--output-dir", str(work), "--compact-pass", "keys",
                                  "--dedupe-buckets", str(dedupe_buckets)])
            log(f"dedupe pass: {dedupe_summary['candidates']} candidates, "
                f"{dedupe_summary['dedupe']['duplicates']} duplicates")
            _game_flags(np.load(work / "games.npy"), label, split_seed,
                        validation_fraction).tofile(work / "game_flags.bin")
            shuffle = ([] if shuffle_seed is None else
                       ["--shuffle-seed", str(shuffle_seed),
                        "--shuffle-buckets", str(shuffle_buckets)])
            summary = run(["--output-dir", str(staging), "--compact-pass", "rows",
                           "--drop-bitmap", str(work / "drop.bin"),
                           "--game-flags", str(work / "game_flags.bin"), *shuffle, *limit])
            shutil.rmtree(work)
        else:
            summary = run(["--output-dir", str(staging), *limit])
        if summary["written"] < 1:
            raise ValueError("no positions passed the filters")

        if compact:
            validation = None
            stats = _compact_label_stats(staging / "rows.npy", internal_per_pawn)
        else:
            games = np.load(staging / "game.npy")
            validation = _game_split(games, label, split_seed, validation_fraction)
            del games
            (staging / "game.npy").unlink()
            stats = _label_stats(staging, internal_per_pawn)
        log("hashing the input file")
        input_identity = {"path": str(source.resolve()), "size": source.stat().st_size,
                          "sha256": sha256_file(source)}

        dropped = summary["dropped"]
        written = int(summary["written"])
        filters = {"min_ply": min_ply, "max_abs_score_internal": max_abs_score,
                   "drop_in_check": not keep_in_check,
                   "drop_capture_move": not keep_capture_moves}
        sampling = {"sample_rate": sample_rate, "seed": seed, "max_positions": max_positions,
                    "rule": "splitmix64(seed_mix ^ splitmix64(chain_offset * 65536 + "
                            "index_in_chain)) < rate * 2^64",
                    "order": "filters, sampling, then dedupe; stops at max_positions"}
        conversion = {"score_units_in_source": "stockfish_internal_side_to_move",
                      "internal_per_pawn": internal_per_pawn,
                      "score_cp": f"internal * 100 / {internal_per_pawn:g}",
                      "target": "tanh(score_cp / 800)",
                      "result": "binpack result, side to move (-1, 0, 1)"}
        config = {"feature_layout_id": DATASET_FEATURE_LAYOUT_ID, "seed": split_seed,
                  "validation_fraction": validation_fraction,
                  "group_key": "binpack_game",
                  "split_rule": "blake2b_64(f'{seed}\\0{label}:{game_offset}') < fraction * 2**64",
                  "dedupe": "zobrist_first_occurrence_in_file_order",
                  "binpack": {"label": label, "byte_range": summary["byte_range"],
                              "start_byte": start_byte, "end_byte": end_byte,
                              "filters": filters, "sampling": sampling,
                              "conversion": conversion,
                              "exclude_packed": [str(Path(d)) for d in exclude_packed]}}
        shard = {"index": 0, "path": str(source), "sha256": input_identity["sha256"],
                 "size": input_identity["size"], "byte_range": summary["byte_range"],
                 "record_count": written + dropped["duplicate"] + dropped["excluded_existing"],
                 "kept": written,
                 "duplicates_dropped": dropped["duplicate"] + dropped["excluded_existing"],
                 "label_source": LABEL_SOURCE, "quiet_filter_policy": QUIET_POLICY}
        here = Path(__file__).resolve()
        provenance = {
            "generator": {"name": "import_binpack", "version": IMPORTER_VERSION,
                          "source_sha256": sha256_file(here)},
            "converter": {"path": str(converter.resolve()), "sha256": sha256_file(converter),
                          "sources": {name: sha256_file(_REPO / name)
                                      for name in _CONVERTER_SOURCES
                                      if (_REPO / name).is_file()}},
            "input": input_identity,
            "dataset_url": DATASET_URL,
            "attribution": ATTRIBUTION,
            "license": LICENSE,
            "format_sources": [
                "nodchip/Stockfish docs/binpack.md (format description)",
                "https://github.com/Sopel97/nnue_data_compress (MIT reference implementation)",
            ],
            "converter_summary": summary,
            "label_stats": stats,
        }
        if compact:
            provenance["dedupe_pass_summary"] = dedupe_summary
            return publish_compact(staging, output, train_rows=int(summary["train_rows"]),
                                   contract=binpack_contract(internal_per_pawn), config=config,
                                   shards=[shard], input_rows=shard["record_count"],
                                   train_order=train_order_record(shuffle_seed, shuffle_buckets),
                                   extra={"binpack_provenance": provenance})
        manifest = publish_packed(staging, output, validation,
                                  contract=binpack_contract(internal_per_pawn), config=config,
                                  shards=[shard], input_rows=shard["record_count"],
                                  extra={"binpack_provenance": provenance})
        return manifest
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source", type=Path, help="binpack file (a byte prefix is fine)")
    parser.add_argument("output", type=Path, help="new packed dataset directory (under data/)")
    parser.add_argument("--converter", type=Path,
                        help="binpack_convert binary (default: $BINPACK_CONVERT or "
                             "build/binpack_convert)")
    parser.add_argument("--max-positions", type=int,
                        help="stop after writing this many rows")
    parser.add_argument("--sample-rate", type=float, default=1.0,
                        help="seeded fraction of filtered positions to keep, in (0, 1]")
    parser.add_argument("--seed", type=int, default=0, help="sampling seed")
    parser.add_argument("--min-ply", type=int, default=DEFAULT_MIN_PLY,
                        help="drop positions before this game ply")
    parser.add_argument("--max-abs-score", type=int, default=DEFAULT_MAX_ABS_SCORE,
                        help="drop |score| above this many internal units")
    parser.add_argument("--keep-in-check", action="store_true",
                        help="keep positions whose side to move is in check")
    parser.add_argument("--keep-capture-moves", action="store_true",
                        help="keep positions whose recorded move is a capture")
    parser.add_argument("--internal-per-pawn", type=float, default=DEFAULT_INTERNAL_PER_PAWN,
                        help="Stockfish internal units per 100 cp")
    parser.add_argument("--start-byte", type=int, default=0,
                        help="first chunk that starts at or after this offset")
    parser.add_argument("--end-byte", type=int,
                        help="stop before the first chunk starting at or after this offset")
    parser.add_argument("--validation-fraction", type=float, default=0.02)
    parser.add_argument("--split-seed", type=int, default=0)
    parser.add_argument("--exclude-packed", type=Path, nargs="+", default=[],
                        help="packed datasets whose positions are dropped (cross-source dedupe)")
    parser.add_argument("--allow-corrupt-chunks", action="store_true")
    parser.add_argument("--compact", action="store_true",
                        help="write a compact dataset (28 bytes per row, external dedupe)")
    parser.add_argument("--dedupe-buckets", type=int, default=DEFAULT_DEDUPE_BUCKETS,
                        help="bucket files for the --compact external dedupe")
    parser.add_argument("--shuffle-seed", type=int, default=0,
                        help="seed of the --compact train-row pre-shuffle (default 0)")
    parser.add_argument("--shuffle-buckets", type=int, default=DEFAULT_SHUFFLE_BUCKETS,
                        help="temp bucket files for the pre-shuffle (power of two)")
    parser.add_argument("--no-shuffle", action="store_true",
                        help="--compact: keep the train rows in file order")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        manifest = import_binpack(
            args.source, args.output, converter=args.converter,
            max_positions=args.max_positions, sample_rate=args.sample_rate, seed=args.seed,
            min_ply=args.min_ply, max_abs_score=args.max_abs_score,
            keep_in_check=args.keep_in_check, keep_capture_moves=args.keep_capture_moves,
            internal_per_pawn=args.internal_per_pawn, start_byte=args.start_byte,
            end_byte=args.end_byte, validation_fraction=args.validation_fraction,
            split_seed=args.split_seed, exclude_packed=args.exclude_packed,
            allow_corrupt_chunks=args.allow_corrupt_chunks,
            compact=args.compact, dedupe_buckets=args.dedupe_buckets,
            shuffle_seed=None if args.no_shuffle else args.shuffle_seed,
            shuffle_buckets=args.shuffle_buckets,
            log=lambda line: print(line, file=sys.stderr, flush=True))
    except (OSError, RuntimeError, ValueError) as error:
        print(f"binpack import failed: {error}", file=sys.stderr)
        return 1
    provenance = manifest["binpack_provenance"]
    print(json.dumps({"records": manifest["records"],
                      "converter": {key: provenance["converter_summary"][key] for key in
                                    ("byte_range", "chunks", "chunks_truncated", "games",
                                     "decoded", "dropped", "written", "elapsed_seconds",
                                     "decoded_per_second")},
                      "label_stats": provenance["label_stats"]}, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["ATTRIBUTION", "BINPACK_SOURCE", "binpack_contract", "import_binpack", "main"]
