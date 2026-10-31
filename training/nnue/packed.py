"""Pack labeled-position shards into one memory-mapped training dataset.

The single-file handoff (``training.nnue.manifest``) rebuilds every row with
python-chess and proves split membership per row, which does not scale past a
few million rows. This tool validates every record once, with the same
checks as the handoff, and writes fixed-width NumPy columns that training
reads by index:

- ``board.npy`` (N, 64) uint8 piece codes (1-6 white pawn..king, 7-12 black)
- ``side_to_move.npy`` uint8 (1 = white), ``target.npy`` float32 teacher target,
  ``result.npy`` int8 game result for the side to move (-128 when unknown),
  ``source.npy`` uint8, ``phase.npy`` uint8 (index into ``PHASES``),
  ``zobrist.npy`` uint64
- ``train_index.npy`` / ``validation_index.npy`` int64 row numbers

Positions are deduplicated across all shards by Zobrist key; the first
occurrence wins, in ``--shards`` directory order, then shard file order, then
line order. The split is per ``root_game_id`` (``game_id`` when absent): a
group goes to validation when ``blake2b(seed, group)`` falls below the
validation fraction, so a game never spans both splits. Provenance is kept per
shard: each shard's data and manifest hashes, record counts, teacher identity
hash, and quiet-filter policy are listed in ``packed.manifest.json``, which
also hashes every column file. Output is staged and published by renaming the
finished directory, so a failed build leaves nothing behind.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import os
import shutil
import sys
from pathlib import Path

import numpy as np

from .compact import COLUMN_NAMES as COMPACT_COLUMNS
from .compact import COMPACT_VERSION, ROWS_FILE, decode_rows, load_compact
from .dataset import DATASET_FEATURE_LAYOUT_ID
from .manifest import _iter_records, _load_json, _provenance_contract, _sha256
from .spec import BOARD_SQUARES, FEATURES_PER_KING, NON_KING_PIECE_TYPES


PACKED_VERSION = 1
PACKED_KIND = "nnue-packed-dataset"
MANIFEST_NAME = "packed.manifest.json"
NO_RESULT = -128
PHASES = ("opening", "middlegame", "endgame")
COLUMNS = {
    "board": (np.uint8, (BOARD_SQUARES,)),
    "side_to_move": (np.uint8, ()),
    "target": (np.float32, ()),
    "result": (np.int8, ()),
    "source": (np.uint8, ()),
    "phase": (np.uint8, ()),
    "zobrist": (np.uint64, ()),
}
INDEX_FILES = ("train_index", "validation_index")
# White-perspective material per piece code; kings count zero.
_MATERIAL = np.array([0, 1, 3, 3, 5, 9, 0, -1, -3, -3, -5, -9, 0], dtype=np.int64)


def _split_key(seed: int, group: str) -> int:
    digest = hashlib.blake2b(f"{seed}\0{group}".encode(), digest_size=8).digest()
    return int.from_bytes(digest, "big")


def _canonical_sha256(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def discover_shards(directories) -> list[tuple[Path, Path]]:
    """Return ``(data, manifest)`` pairs in directory order, then name order."""
    shards = []
    for directory in directories:
        found = []
        for manifest_path in sorted(Path(directory).glob("*.manifest.json")):
            manifest = _load_json(manifest_path)
            data_path = manifest_path.with_name(str(manifest.get("output_path")))
            if data_path.is_file():
                found.append((data_path, manifest_path))
        if not found:
            raise ValueError(f"no complete shards in {directory}")
        shards.extend(found)
    return shards


def _pack_shard(job):
    """Validate one shard and save its rows as a NumPy part file."""
    index, data_path, manifest_path, part_path, seed, fraction = job
    data_path, manifest_path = Path(data_path), Path(manifest_path)
    provenance = _load_json(manifest_path)
    teacher, contract = _provenance_contract(provenance)
    data_sha256 = _sha256(data_path)
    if provenance.get("output_sha256") != data_sha256:
        raise ValueError(f"{data_path}: checksum does not match {manifest_path}")
    threshold = int(fraction * (1 << 64))
    columns = {name: [] for name in COLUMNS}
    validation = []
    split_cache: dict[str, bool] = {}
    try:
        for metadata, position in _iter_records(data_path, float(contract["target_scale"]),
                                                provenance):
            if "opening_cluster_id" in metadata:
                raise ValueError("opening_cluster_id isolation is not supported when packing")
            if not metadata["verified_teacher_label"]:
                raise ValueError("every packed record needs a verified teacher label")
            group = str(metadata["root_game_id"])
            if group not in split_cache:
                split_cache[group] = _split_key(seed, group) < threshold
            validation.append(split_cache[group])
            columns["board"].append(position.board)
            columns["side_to_move"].append(position.side_to_move)
            columns["target"].append(position.target)
            columns["result"].append(metadata.get("result_stm", NO_RESULT))
            columns["source"].append(position.source)
            columns["phase"].append(PHASES.index(metadata["phase"]))
            columns["zobrist"].append(position.zobrist)
    except ValueError as error:
        raise ValueError(f"{data_path}: {error}") from error
    count = len(validation)
    if count != provenance.get("record_count"):
        raise ValueError(f"{data_path}: record count does not match {manifest_path}")
    arrays = {
        name: (np.frombuffer(b"".join(values), dtype=np.uint8).reshape(-1, BOARD_SQUARES)
               if name == "board" else np.array(values, dtype=COLUMNS[name][0]))
        for name, values in columns.items()
    }
    arrays["validation"] = np.array(validation, dtype=bool)
    np.savez(part_path, **arrays)
    label_config = provenance.get("label_config", {})
    quiet = provenance.get("quiet_filter")
    return {
        "index": index,
        "path": str(data_path),
        "sha256": data_sha256,
        "manifest_path": str(manifest_path),
        "manifest_sha256": _sha256(manifest_path),
        "record_count": count,
        "score_contract": contract,
        "teacher_identity_sha256": _canonical_sha256(teacher.get("identity")),
        "label_source": label_config.get("label_source", "teacher_process"),
        "quiet_filter_policy": quiet.get("policy") if isinstance(quiet, dict) else None,
    }


def build_packed(shard_dirs, output: Path, *, validation_fraction: float = 0.02,
                 seed: int = 0, workers: int = 1, log=None) -> dict[str, object]:
    """Validate, deduplicate, split, and publish a packed dataset at ``output``."""
    output = Path(output)
    if output.exists():
        raise ValueError(f"{output} already exists")
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be in (0, 1)")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    shards = discover_shards(shard_dirs)
    staging = output.with_name(f".{output.name}.staging")
    if staging.exists():
        shutil.rmtree(staging)
    parts = staging / "parts"
    parts.mkdir(parents=True)
    try:
        jobs = [(index, str(data), str(manifest), str(parts / f"{index:06d}.npz"), seed,
                 validation_fraction) for index, (data, manifest) in enumerate(shards)]
        summaries = []
        with multiprocessing.get_context("spawn").Pool(max(1, workers)) as pool:
            for summary in pool.imap(_pack_shard, jobs):
                summaries.append(summary)
                if log:
                    log(f"validated {len(summaries)}/{len(jobs)} shards "
                        f"({Path(summary['path']).name}: {summary['record_count']} rows)")
        contract = summaries[0]["score_contract"]
        if any(summary["score_contract"] != contract for summary in summaries):
            raise ValueError("shards disagree on the score contract")

        # First occurrence wins: np.unique returns the first index of each key.
        keys = np.concatenate([np.load(parts / f"{s['index']:06d}.npz")["zobrist"]
                               for s in summaries])
        _, first = np.unique(keys, return_index=True)
        keep = np.zeros(len(keys), dtype=bool)
        keep[first] = True
        total = int(keep.sum())
        del keys, first

        files = {name: np.lib.format.open_memmap(
                     staging / f"{name}.npy", mode="w+", dtype=dtype, shape=(total, *shape))
                 for name, (dtype, shape) in COLUMNS.items()}
        validation = np.zeros(total, dtype=bool)
        start = row = 0
        for summary in summaries:
            with np.load(parts / f"{summary['index']:06d}.npz") as part:
                count = summary["record_count"]
                mask = keep[start:start + count]
                kept = int(mask.sum())
                for name, array in files.items():
                    array[row:row + kept] = part[name][mask]
                validation[row:row + kept] = part["validation"][mask]
            summary["kept"] = kept
            summary["duplicates_dropped"] = count - kept
            del summary["score_contract"]
            start += count
            row += kept
        for array in files.values():
            array.flush()
        del files
        shutil.rmtree(parts)
        config = {"feature_layout_id": DATASET_FEATURE_LAYOUT_ID, "seed": seed,
                  "validation_fraction": validation_fraction,
                  "group_key": "root_game_id",
                  "split_rule": "blake2b_64(f'{seed}\\0{root_game_id}') < fraction * 2**64",
                  "dedupe": "zobrist_first_occurrence_in_shard_order",
                  "shard_dirs": [str(Path(directory)) for directory in shard_dirs]}
        return publish_packed(staging, output, validation, contract=contract, config=config,
                              shards=summaries, input_rows=int(len(keep)))
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def publish_packed(staging: Path, output: Path, validation, *, contract, config, shards,
                   input_rows: int, extra: dict | None = None) -> dict[str, object]:
    """Write the split indices and manifest for finished columns, then publish.

    ``staging`` holds one ``.npy`` file per ``COLUMNS`` entry; ``validation``
    is the per-row validation flag. ``extra`` adds top-level manifest keys
    (provenance for non-shard sources such as ``training.import_binpack``).
    The staging directory is renamed to ``output`` last.
    """
    staging, output = Path(staging), Path(output)
    validation = np.asarray(validation, dtype=bool)
    total = int(len(validation))
    np.save(staging / "train_index.npy", np.flatnonzero(~validation).astype(np.int64))
    np.save(staging / "validation_index.npy", np.flatnonzero(validation).astype(np.int64))

    columns = {name: np.load(staging / f"{name}.npy", mmap_mode="r")
               for name in ("source", "phase", "result")}
    if any(len(column) != total for column in columns.values()):
        raise ValueError("packed columns and the split disagree on the row count")
    train_rows = int((~validation).sum())
    manifest = {
        "manifest_version": PACKED_VERSION,
        "kind": PACKED_KIND,
        "feature_layout_id": DATASET_FEATURE_LAYOUT_ID,
        "score_contract": contract,
        "config": config,
        "config_sha256": _canonical_sha256(config),
        "records": {
            "input": int(input_rows),
            "duplicates_dropped": int(input_rows - total),
            "total": total,
            "train": train_rows,
            "validation": total - train_rows,
            "train_with_result": int((columns["result"][~validation] != NO_RESULT).sum()),
            "sources": {str(value): int(count) for value, count in
                        zip(*np.unique(columns["source"], return_counts=True))},
            "phases": {PHASES[value]: int(count) for value, count in
                       zip(*np.unique(columns["phase"], return_counts=True))},
        },
        "shards": shards,
        "files": {},
    }
    del columns
    if extra:
        manifest.update(extra)
    for name in (*COLUMNS, *INDEX_FILES):
        path = staging / f"{name}.npy"
        array = np.load(path, mmap_mode="r")
        manifest["files"][name] = {"path": path.name, "sha256": _sha256(path),
                                   "dtype": array.dtype.str, "shape": list(array.shape)}
    (staging / MANIFEST_NAME).write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(staging, output)
    return manifest


class PackedDataset:
    """Verified, memory-mapped view of a packed dataset directory.

    Reads both layouts: version 1 (one ``.npy`` file per column plus index
    files) and version 2 compact rows (``training.nnue.compact``). ``rows``
    returns the same columns for both (compact datasets have no ``zobrist``).
    Use ``train_count``, ``train_permutation`` and ``train_sample`` rather
    than ``train_index``, which a compact dataset only builds on request.
    """

    def __init__(self, directory: Path, *, verify_hashes: bool = True):
        self.directory = Path(directory)
        self.manifest_path = self.directory / MANIFEST_NAME
        self.manifest = _load_json(self.manifest_path)
        self.manifest_sha256 = _sha256(self.manifest_path)
        manifest = self.manifest
        version = manifest.get("manifest_version")
        if (manifest.get("kind") != PACKED_KIND
                or version not in (PACKED_VERSION, COMPACT_VERSION)
                or manifest.get("feature_layout_id") != DATASET_FEATURE_LAYOUT_ID):
            raise ValueError("unsupported packed dataset manifest")
        if manifest.get("config_sha256") != _canonical_sha256(manifest.get("config")):
            raise ValueError("packed dataset configuration checksum mismatch")
        self.score_contract = manifest["score_contract"]
        if (self.score_contract.get("perspective") != "side_to_move"
                or self.score_contract.get("target_units") != "normalized_evaluator_units"):
            raise ValueError("packed dataset score contract is unsupported")
        self.compact = version == COMPACT_VERSION
        self.pre_shuffled = False
        if self.compact:
            load_compact(self, manifest, verify_hashes)
            return
        self.arrays = {}
        for name in (*COLUMNS, *INDEX_FILES):
            entry = manifest["files"][name]
            path = self.directory / entry["path"]
            if verify_hashes and _sha256(path) != entry["sha256"]:
                raise ValueError(f"packed dataset file {path.name} does not match its manifest")
            array = np.load(path, mmap_mode="r")
            if array.dtype.str != entry["dtype"] or list(array.shape) != entry["shape"]:
                raise ValueError(f"packed dataset file {path.name} has the wrong shape or dtype")
            self.arrays[name] = array
        records = manifest["records"]
        total = records["total"]
        if any(len(self.arrays[name]) != total for name in COLUMNS):
            raise ValueError("packed dataset columns disagree on the row count")
        train, validation = self.arrays["train_index"], self.arrays["validation_index"]
        if len(train) != records["train"] or len(validation) != records["validation"]:
            raise ValueError("packed dataset split counts do not match its manifest")
        if verify_hashes:
            membership = np.bincount(np.concatenate((train, validation)), minlength=total)
            if len(membership) != total or not (membership == 1).all():
                raise ValueError("packed train/validation indices must partition the rows")
        self._train_index = train
        self.train_count = int(len(train))
        self.validation_index = validation

    @property
    def train_index(self):
        """Train row numbers (built as ``arange`` for a compact dataset)."""
        if self.compact:
            return np.arange(self.train_count, dtype=np.int64)
        return self._train_index

    def train_permutation(self, rng):
        """A seeded permutation of the train rows.

        Version 1 returns ``rng.permutation(train_index)`` as before. A compact
        dataset shuffles ``arange(train_count)`` (uint32 when it fits) with the
        same generator calls, so the i-th entry is the compact row of the
        version-1 permutation's i-th entry after ``convert_packed``.
        """
        if not self.compact:
            return rng.permutation(self._train_index)
        dtype = np.uint32 if self.train_count <= np.iinfo(np.uint32).max else np.int64
        order = np.arange(self.train_count, dtype=dtype)
        rng.shuffle(order)
        return order

    def train_sample(self, rng, size: int):
        """``size`` distinct train rows chosen like ``rng.choice(train_index, ...)``."""
        if not self.compact:
            return rng.choice(self._train_index, size=size, replace=False)
        return rng.choice(self.train_count, size=size, replace=False)

    def file_sha256(self, name: str) -> str:
        return self.manifest["files"][name]["sha256"]

    def validation_sha256(self) -> str:
        """Identity of the validation split: the index file, or for a compact
        dataset the rows file hash plus the validation row range."""
        if not self.compact:
            return self.file_sha256("validation_index")
        return _canonical_sha256({"rows_sha256": self.file_sha256(ROWS_FILE),
                                  "validation_rows": [self.train_count,
                                                      self.manifest["records"]["total"]]})

    def rows(self, index, names=None):
        """Return the columns for ``index`` (sorted for memory-map locality).

        ``names`` limits the columns; by default every column is returned.
        """
        index = np.sort(np.asarray(index, dtype=np.int64))
        if self.compact:
            raw = np.asarray(self.arrays[ROWS_FILE][index])
            return decode_rows(raw, COMPACT_COLUMNS if names is None else names)
        return {name: np.asarray(array[index]) for name, array in self.arrays.items()
                if name in COLUMNS and (names is None or name in names)}


def halfkp_bags(boards):
    """Return ``(white_indices, black_indices, offsets)`` HalfKP bags.

    Matches ``features.feature_indices`` per row (as multisets; the sum is
    order-independent) and is computed for a whole batch with NumPy.
    """
    boards = np.asarray(boards, dtype=np.uint8)
    white_king = boards == 6
    black_king = boards == 12
    if not (white_king.sum(axis=1) == 1).all() or not (black_king.sum(axis=1) == 1).all():
        raise ValueError("every board needs exactly one king of each color")
    white_king_square = np.argmax(white_king, axis=1)
    black_king_square = np.argmax(black_king, axis=1)
    pieces = (boards != 0) & ~white_king & ~black_king
    rows, squares = np.nonzero(pieces)
    codes = boards[rows, squares].astype(np.int64)
    white_piece = (codes <= 6).astype(np.int64)
    piece_type = (codes - 1) % 6
    piece_square_size = NON_KING_PIECE_TYPES * BOARD_SQUARES
    white = (white_king_square[rows] * FEATURES_PER_KING
             + (1 - white_piece) * piece_square_size + piece_type * BOARD_SQUARES + squares)
    black = ((black_king_square[rows] ^ 56) * FEATURES_PER_KING
             + white_piece * piece_square_size + piece_type * BOARD_SQUARES + (squares ^ 56))
    counts = pieces.sum(axis=1)
    offsets = np.concatenate(([0], np.cumsum(counts)[:-1])).astype(np.int64)
    return white, black, offsets


def output_buckets(boards, buckets: int) -> np.ndarray:
    """Per-row output bucket (``spec.output_bucket``) from the packed board column."""
    boards = np.asarray(boards, dtype=np.uint8)
    non_king = ((boards != 0) & (boards != 6) & (boards != 12)).sum(axis=1).astype(np.int64)
    return np.minimum(buckets - 1, (non_king + 1) * buckets // 32)


def white_material(boards) -> np.ndarray:
    """White-perspective material (pawn 1, minor 3, rook 5, queen 9) per row."""
    return _MATERIAL[np.asarray(boards, dtype=np.int64)].sum(axis=1)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("output", type=Path, help="new packed dataset directory")
    parser.add_argument("--shards", type=Path, nargs="+", required=True,
                        help="shard directories, highest dedupe priority first")
    parser.add_argument("--validation-fraction", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int,
                        default=max(1, (multiprocessing.cpu_count() or 2) - 1))
    args = parser.parse_args(argv)
    try:
        manifest = build_packed(args.shards, args.output,
                                validation_fraction=args.validation_fraction,
                                seed=args.seed, workers=args.workers,
                                log=lambda line: print(line, file=sys.stderr, flush=True))
    except (OSError, ValueError) as error:
        print(f"packing failed: {error}", file=sys.stderr)
        return 1
    print(json.dumps(manifest["records"], indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["NO_RESULT", "PHASES", "PackedDataset", "build_packed", "halfkp_bags",
           "publish_packed", "white_material"]
