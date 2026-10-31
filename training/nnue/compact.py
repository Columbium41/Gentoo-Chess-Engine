"""Compact packed datasets: one 28-byte row per position.

A compact dataset (``packed.manifest.json`` with ``manifest_version`` 2 and
``layout`` ``compact-v1``) holds the same rows as a ``training.nnue.packed``
dataset in a single file, ``rows.npy`` (N x 28 uint8, little endian):

=========  =====  ==========================================================
bytes      size   field
=========  =====  ==========================================================
[0, 8)     8      occupancy bitboard, bit ``s`` = square ``s`` (a1 = 0)
[8, 24)    16     piece codes (1-6 white P..K, 7-12 black P..K) of the
                  occupied squares in ascending square order, two per byte,
                  low nibble first; unused nibbles are 0 (at most 32 pieces)
[24, 26)   2      target as int16: ``round(target * 32767)``, half away from
                  zero; decoded as ``float32(q / 32767)``
26         1      flags: bit 0 side to move (1 = white); bits 1-2 result
                  code (0 unknown, 1 loss, 2 draw, 3 win, side to move);
                  bits 3-4 phase (index into ``packed.PHASES``); bits 5-7 0
27         1      source
=========  =====  ==========================================================

Train rows come first and validation rows last, so the split is two
contiguous ranges recorded in the manifest and no index files are stored.
Validation rows keep the source order. Train rows are either in source order
or, by default for new builds, pre-shuffled (manifest ``train_order``,
``shuffle_rule``): train row ``i`` goes to bucket ``h1(i) >> (64 - log2 B)``,
buckets are concatenated in order, and each bucket is ordered by
``h2(b, j)`` of the row's arrival index ``j`` in it. ``train_packed`` reads a
pre-shuffled dataset in large sequential chunks (``chunked_epoch_plan``)
instead of one random page per row. There is no per-row Zobrist key: dedupe and the per-game
split happen at build time, and the parity held-out proof compares boards
(``train_board_matches``) instead of keys.

Decoding gives the ``packed`` columns (``board``, ``side_to_move``,
``target``, ``result``, ``source``, ``phase``) exactly, except that the
target is quantized to a step of 1/32767 (maximum error 1/65534, about
1.5e-5). A dataset whose targets are already on that grid converts and
trains bit-identically.

``python -m training.nnue.compact convert SRC DST`` converts an existing
packed dataset; ``training.import_binpack --compact`` writes one directly.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

COMPACT_VERSION = 2
COMPACT_LAYOUT = "compact-v1"
ROW_BYTES = 28
MAX_PIECES = 32
TARGET_QUANTUM = 32767
NO_RESULT = -128  # packed.NO_RESULT
ROWS_FILE = "rows"
ROW_LAYOUT = {
    "row_bytes": ROW_BYTES,
    "byte_order": "little",
    "fields": [
        {"name": "occupancy", "offset": 0, "bytes": 8,
         "meaning": "uint64 bitboard, bit s = square s (a1 = 0)"},
        {"name": "pieces", "offset": 8, "bytes": 16,
         "meaning": "piece codes 1-12 of occupied squares in ascending square order, "
                    "two per byte, low nibble first, unused nibbles 0"},
        {"name": "target", "offset": 24, "bytes": 2,
         "meaning": "int16 round(target * 32767) half away from zero; "
                    "decoded float32(q / 32767)"},
        {"name": "flags", "offset": 26, "bytes": 1,
         "meaning": "bit 0 side to move (1 = white); bits 1-2 result code "
                    "(0 unknown, 1 loss, 2 draw, 3 win); bits 3-4 phase; bits 5-7 zero"},
        {"name": "source", "offset": 27, "bytes": 1, "meaning": "uint8 source id"},
    ],
    "target_quantum": TARGET_QUANTUM,
    "target_max_abs_error": 1.0 / (2 * TARGET_QUANTUM),
    "max_pieces": MAX_PIECES,
    "split": "train rows [0, train), validation rows [train, total)",
}
# Decoded columns: dtype and per-row shape, as in ``packed.COLUMNS``.
COLUMN_SPECS = {
    "board": (np.uint8, (64,)),
    "side_to_move": (np.uint8, ()),
    "target": (np.float32, ()),
    "result": (np.int8, ()),
    "source": (np.uint8, ()),
    "phase": (np.uint8, ()),
}
COLUMN_NAMES = tuple(COLUMN_SPECS)
_RESULT_CODES = np.array([NO_RESULT, -1, 0, 1], dtype=np.int8)
DEFAULT_SHUFFLE_BUCKETS = 128
SHUFFLE_RULE = ("train row i (source order) goes to bucket "
                "splitmix64(splitmix64(seed ^ 0x73687566666C65) ^ splitmix64(i)) >> (64 - log2 B); "
                "buckets in order; within bucket b, rows sorted by "
                "splitmix64(splitmix64(seed ^ 0x6F72646572) ^ splitmix64(b << 40 | j)), "
                "j = arrival index in the bucket")
_MASK64 = (1 << 64) - 1


def _splitmix64_int(value: int) -> int:
    value = (value + 0x9E3779B97F4A7C15) & _MASK64
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & _MASK64
    return value ^ (value >> 31)


def splitmix64(values) -> np.ndarray:
    """Vectorized splitmix64 finalizer (wrapping uint64), as in binpack_convert."""
    x = np.asarray(values, dtype=np.uint64)
    with np.errstate(over="ignore"):
        x = x + np.uint64(0x9E3779B97F4A7C15)
        x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


def _validate_shuffle_buckets(buckets: int) -> int:
    if not (1 <= buckets <= 4096 and buckets & (buckets - 1) == 0):
        raise ValueError("shuffle buckets must be a power of two in [1, 4096]")
    return buckets


def shuffle_buckets_of(ordinals, seed: int, buckets: int) -> np.ndarray:
    """Bucket of each train ordinal under ``SHUFFLE_RULE``."""
    bits = _validate_shuffle_buckets(buckets).bit_length() - 1
    if bits == 0:
        return np.zeros(len(ordinals), dtype=np.int64)
    mix = np.uint64(_splitmix64_int(seed ^ 0x73687566666C65))
    return (splitmix64(mix ^ splitmix64(ordinals)) >> np.uint64(64 - bits)).astype(np.int64)


def shuffle_bucket_order(bucket: int, count: int, seed: int) -> np.ndarray:
    """Order of the ``count`` rows that arrived in ``bucket`` under ``SHUFFLE_RULE``."""
    mix = np.uint64(_splitmix64_int(seed ^ 0x6F72646572))
    keys = splitmix64(mix ^ splitmix64((np.uint64(bucket) << np.uint64(40))
                                       | np.arange(count, dtype=np.uint64)))
    return np.argsort(keys, kind="stable")


class ShuffleWriter:
    """Writes train rows pre-shuffled with bounded memory (``SHUFFLE_RULE``).

    ``append`` routes rows (in train-ordinal order) to bucket files in
    ``directory``; ``drain`` writes each bucket, ordered, into ``out`` and
    deletes it. Temp disk equals the train rows; memory is one bucket.
    """

    def __init__(self, directory: Path, seed: int, buckets: int = DEFAULT_SHUFFLE_BUCKETS):
        self.directory, self.seed, self.buckets = Path(directory), seed, buckets
        _validate_shuffle_buckets(buckets)
        self.directory.mkdir(parents=True)
        self.files = [open(self.directory / f"shuffle-{b}.bin", "wb") for b in range(buckets)]
        self.ordinal = 0

    def append(self, rows: np.ndarray) -> None:
        bucket = shuffle_buckets_of(np.arange(self.ordinal, self.ordinal + len(rows),
                                              dtype=np.uint64), self.seed, self.buckets)
        self.ordinal += len(rows)
        order = np.argsort(bucket, kind="stable")
        bounds = np.searchsorted(bucket[order], np.arange(self.buckets + 1))
        for b in range(self.buckets):
            if bounds[b] < bounds[b + 1]:
                self.files[b].write(rows[order[bounds[b]:bounds[b + 1]]].tobytes())

    def drain(self, out, start: int = 0) -> int:
        """Write all buckets into ``out[start:]``; returns the next row."""
        for handle in self.files:
            handle.close()
        row = start
        for b in range(self.buckets):
            path = self.directory / f"shuffle-{b}.bin"
            rows = np.fromfile(path, dtype=np.uint8).reshape(-1, ROW_BYTES)
            out[row:row + len(rows)] = rows[shuffle_bucket_order(b, len(rows), self.seed)]
            row += len(rows)
            path.unlink()
        self.directory.rmdir()
        return row


def train_order_record(seed: int | None, buckets: int) -> dict:
    """The manifest ``train_order`` entry."""
    if seed is None:
        return {"shuffled": False, "order": "source order"}
    return {"shuffled": True, "seed": int(seed), "buckets": int(buckets), "rule": SHUFFLE_RULE}


def chunked_epoch_plan(train_count: int, rng, chunk_rows: int, buffer_chunks: int,
                       epoch_rows: int | None = None) -> list[tuple[list, int, int]]:
    """One epoch of sequential reading for a pre-shuffled dataset.

    The train range is cut into ``chunk_rows`` chunks whose order is a
    permutation drawn from ``rng``; consecutive groups of ``buffer_chunks``
    chunks form buffers whose rows are shuffled with a per-buffer seed (also
    drawn from ``rng``, all up front). Returns ``[(ranges, seed, take)]``:
    read the ``(start, end)`` ranges, permute by ``default_rng(seed)``, keep
    the first ``take`` rows (``epoch_rows`` truncates the last buffer).
    """
    if chunk_rows < 1 or buffer_chunks < 1:
        raise ValueError("chunk_rows and buffer_chunks must be positive")
    chunks = -(-train_count // chunk_rows)
    order = rng.permutation(chunks)
    groups = [order[start:start + buffer_chunks] for start in range(0, chunks, buffer_chunks)]
    seeds = rng.integers(0, 1 << 63, size=len(groups))
    limit = train_count if epoch_rows is None else min(epoch_rows, train_count)
    plan, total = [], 0
    for group, seed in zip(groups, seeds):
        if total >= limit:
            break
        ranges = [(int(c) * chunk_rows, min(train_count, (int(c) + 1) * chunk_rows))
                  for c in group]
        rows = sum(end - start for start, end in ranges)
        take = min(rows, limit - total)
        plan.append((ranges, int(seed), take))
        total += take
    return plan


def plan_row_ids(entry) -> np.ndarray:
    """Train row numbers of one ``chunked_epoch_plan`` buffer, in training order."""
    ranges, seed, take = entry
    ids = np.concatenate([np.arange(start, end, dtype=np.int64) for start, end in ranges])
    return ids[np.random.default_rng(seed).permutation(len(ids))][:take]
_SLOT = np.arange(MAX_PIECES)


def quantize_target(target) -> np.ndarray:
    """int16 ``round(target * 32767)``, half away from zero; rejects |t| > 1 or NaN."""
    target = np.asarray(target, dtype=np.float32).astype(np.float64)
    if not np.isfinite(target).all() or (np.abs(target) > 1.0).any():
        raise ValueError("compact targets must be finite and in [-1, 1]")
    scaled = target * TARGET_QUANTUM
    return (np.sign(scaled) * np.floor(np.abs(scaled) + 0.5)).astype(np.int16)


def dequantize_target(quantized) -> np.ndarray:
    return (np.asarray(quantized, dtype=np.float64) / TARGET_QUANTUM).astype(np.float32)


def encode_rows(board, side_to_move, target, result, source, phase) -> np.ndarray:
    """Encode ``packed`` columns as (N, 28) compact rows.

    Rejects boards with more than 32 pieces or codes outside 0-12, results
    other than -1/0/1/``NO_RESULT``, phases above 2, and targets outside [-1, 1].
    """
    board = np.asarray(board, dtype=np.uint8)
    if board.ndim != 2 or board.shape[1] != 64:
        raise ValueError("boards must have shape (rows, 64)")
    rows = len(board)
    if (board > 12).any():
        raise ValueError("board codes must be in [0, 12]")
    occupied = board != 0
    counts = occupied.sum(axis=1)
    if (counts > MAX_PIECES).any():
        raise ValueError(f"a board has more than {MAX_PIECES} pieces; compact rows hold at most "
                         f"{MAX_PIECES}")
    out = np.zeros((rows, ROW_BYTES), dtype=np.uint8)
    out[:, 0:8] = np.packbits(occupied, axis=1, bitorder="little")
    codes = np.zeros((rows, MAX_PIECES), dtype=np.uint8)
    codes[_SLOT < counts[:, None]] = board[occupied]
    out[:, 8:24] = codes[:, 0::2] | (codes[:, 1::2] << 4)
    out[:, 24:26] = quantize_target(target).astype("<i2").view(np.uint8).reshape(rows, 2)
    result = np.asarray(result, dtype=np.int64)
    result_code = np.select([result == NO_RESULT, result == -1, result == 0, result == 1],
                            [0, 1, 2, 3], -1)
    if (result_code < 0).any():
        raise ValueError("results must be -1, 0, 1 or NO_RESULT")
    phase = np.asarray(phase, dtype=np.int64)
    if ((phase < 0) | (phase > 2)).any():
        raise ValueError("phase must be 0, 1 or 2")
    side = np.asarray(side_to_move, dtype=np.int64)
    if ((side < 0) | (side > 1)).any():
        raise ValueError("side_to_move must be 0 or 1")
    out[:, 26] = (side | (result_code << 1) | (phase << 3)).astype(np.uint8)
    out[:, 27] = np.asarray(source, dtype=np.uint8)
    return out


def _check_raw(raw) -> np.ndarray:
    raw = np.asarray(raw, dtype=np.uint8)
    if raw.ndim != 2 or raw.shape[1] != ROW_BYTES:
        raise ValueError(f"compact rows must have shape (rows, {ROW_BYTES})")
    return raw


def decode_boards(raw) -> np.ndarray:
    """(N, 64) ``packed`` piece-code boards from compact rows."""
    raw = _check_raw(raw)
    occupied = np.unpackbits(raw[:, 0:8], axis=1, bitorder="little").view(bool)
    counts = occupied.sum(axis=1)
    if (counts > MAX_PIECES).any():
        raise ValueError(f"a compact row has more than {MAX_PIECES} pieces")
    pieces = raw[:, 8:24]
    codes = np.empty((len(raw), MAX_PIECES), dtype=np.uint8)
    codes[:, 0::2] = pieces & 15
    codes[:, 1::2] = pieces >> 4
    board = np.zeros((len(raw), 64), dtype=np.uint8)
    board[occupied] = codes[_SLOT < counts[:, None]]
    return board


def decode_rows(raw, names=COLUMN_NAMES) -> dict[str, np.ndarray]:
    """The requested ``packed`` columns (see ``COLUMN_NAMES``) of compact rows."""
    raw = _check_raw(raw)
    flags = raw[:, 26]
    out = {}
    for name in names:
        if name == "board":
            out[name] = decode_boards(raw)
        elif name == "side_to_move":
            out[name] = flags & 1
        elif name == "target":
            out[name] = dequantize_target(np.ascontiguousarray(raw[:, 24:26]).view("<i2")[:, 0])
        elif name == "result":
            out[name] = _RESULT_CODES[(flags >> 1) & 3]
        elif name == "phase":
            out[name] = (flags >> 3) & 3
        elif name == "source":
            out[name] = raw[:, 27].copy()
        else:
            raise KeyError(f"compact datasets have no column {name!r}")
    return out


def validate_rows(raw) -> None:
    """Reject rows that ``encode_rows`` cannot produce (used before publishing)."""
    raw = _check_raw(raw)
    counts = np.unpackbits(raw[:, 0:8], axis=1).sum(axis=1, dtype=np.int64)
    if (counts > MAX_PIECES).any():
        raise ValueError(f"a compact row has more than {MAX_PIECES} pieces")
    codes = np.empty((len(raw), MAX_PIECES), dtype=np.uint8)
    codes[:, 0::2] = raw[:, 8:24] & 15
    codes[:, 1::2] = raw[:, 8:24] >> 4
    # Used slots hold codes 1-12 and unused slots 0.
    if ((codes != 0) != (_SLOT < counts[:, None])).any() or (codes > 12).any():
        raise ValueError("compact row piece codes are invalid")
    flags = raw[:, 26]
    if (flags >> 5).any() or (((flags >> 3) & 3) > 2).any():
        raise ValueError("compact row flags are invalid")
    if (np.ascontiguousarray(raw[:, 24:26]).view("<i2")[:, 0] == -32768).any():
        raise ValueError("compact row target is out of range")
    if ((codes == 6).sum(axis=1) != 1).any() or ((codes == 12).sum(axis=1) != 1).any():
        raise ValueError("every compact row needs exactly one king of each color")


def scan_rows(path: Path, train_rows: int, chunk_rows: int = 1 << 22):
    """Hash ``rows.npy`` and validate and count its rows in one sequential read.

    Returns ``(sha256, total, train_with_result, sources, phases)``.
    """
    path = Path(path)
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        version = np.lib.format.read_magic(stream)
        read_header = (np.lib.format.read_array_header_1_0 if version == (1, 0)
                       else np.lib.format.read_array_header_2_0)
        shape, fortran, dtype = read_header(stream)
        if fortran or dtype != np.dtype(np.uint8) or len(shape) != 2 or shape[1] != ROW_BYTES:
            raise ValueError(f"{path.name} is not an (N, {ROW_BYTES}) uint8 array")
        header = stream.tell()
        stream.seek(0)
        digest.update(stream.read(header))
        total = int(shape[0])
        with_result = 0
        sources = np.zeros(256, dtype=np.int64)
        phases = np.zeros(4, dtype=np.int64)
        row = 0
        while row < total:
            count = min(chunk_rows, total - row)
            data = stream.read(count * ROW_BYTES)
            if len(data) != count * ROW_BYTES:
                raise ValueError(f"{path.name} is truncated")
            digest.update(data)
            raw = np.frombuffer(data, dtype=np.uint8).reshape(count, ROW_BYTES)
            validate_rows(raw)
            flags = raw[:, 26]
            train_end = max(0, min(count, train_rows - row))
            with_result += int((((flags[:train_end] >> 1) & 3) != 0).sum())
            sources += np.bincount(raw[:, 27], minlength=256)
            phases += np.bincount((flags >> 3) & 3, minlength=4)
            row += count
        if stream.read(1):
            raise ValueError(f"{path.name} has trailing bytes")
    return digest.hexdigest(), total, with_result, sources, phases


def publish_compact(staging: Path, output: Path, *, train_rows: int, contract, config, shards,
                    input_rows: int, train_order: dict, extra: dict | None = None
                    ) -> dict[str, object]:
    """Validate ``staging/rows.npy``, write the compact manifest, and publish.

    Rows ``[0, train_rows)`` are the train split and the rest validation. The
    staging directory is renamed to ``output`` last, as in ``packed.publish_packed``.
    """
    from .dataset import DATASET_FEATURE_LAYOUT_ID
    from .packed import MANIFEST_NAME, PACKED_KIND, PHASES, _canonical_sha256

    staging, output = Path(staging), Path(output)
    path = staging / f"{ROWS_FILE}.npy"
    sha256, total, with_result, sources, phases = scan_rows(path, train_rows)
    if not 0 <= train_rows <= total:
        raise ValueError("train row count exceeds the compact rows")
    if phases[3]:
        raise ValueError("compact row phase is invalid")
    manifest = {
        "manifest_version": COMPACT_VERSION,
        "kind": PACKED_KIND,
        "layout": COMPACT_LAYOUT,
        "row_layout": ROW_LAYOUT,
        "feature_layout_id": DATASET_FEATURE_LAYOUT_ID,
        "score_contract": contract,
        "config": config,
        "config_sha256": _canonical_sha256(config),
        "records": {
            "input": int(input_rows),
            "duplicates_dropped": int(input_rows - total),
            "total": total,
            "train": int(train_rows),
            "validation": total - int(train_rows),
            "train_with_result": with_result,
            "sources": {str(value): int(count) for value, count in enumerate(sources) if count},
            "phases": {PHASES[value]: int(count) for value, count in enumerate(phases[:3])
                       if count},
        },
        "shards": shards,
        "train_order": train_order,
        "files": {ROWS_FILE: {"path": path.name, "sha256": sha256, "dtype": "|u1",
                              "shape": [total, ROW_BYTES]}},
    }
    if extra:
        manifest.update(extra)
    (staging / MANIFEST_NAME).write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(staging, output)
    return manifest


def load_compact(dataset, manifest: dict, verify_hashes: bool) -> None:
    """Fill a ``PackedDataset`` from a verified compact manifest."""
    from .packed import _sha256

    if manifest.get("layout") != COMPACT_LAYOUT or manifest.get("row_layout") != ROW_LAYOUT:
        raise ValueError("unsupported compact packed dataset layout")
    entry = manifest["files"][ROWS_FILE]
    path = dataset.directory / entry["path"]
    if verify_hashes and _sha256(path) != entry["sha256"]:
        raise ValueError(f"packed dataset file {path.name} does not match its manifest")
    rows = np.load(path, mmap_mode="r")
    if rows.dtype.str != entry["dtype"] or list(rows.shape) != entry["shape"]:
        raise ValueError(f"packed dataset file {path.name} has the wrong shape or dtype")
    records = manifest["records"]
    total, train = records["total"], records["train"]
    if (len(rows) != total or not 0 <= train <= total
            or records["validation"] != total - train):
        raise ValueError("packed dataset split counts do not match its manifest")
    order = manifest.get("train_order")
    if order is not None and order not in (
            train_order_record(None, 0),
            train_order_record(order.get("seed"), order.get("buckets"))
            if isinstance(order, dict) and isinstance(order.get("seed"), int)
            and isinstance(order.get("buckets"), int) else None):
        raise ValueError("compact dataset train_order is unsupported")
    dataset.pre_shuffled = bool(order and order["shuffled"])
    dataset.arrays = {ROWS_FILE: rows}
    dataset.train_count = int(train)
    dataset.validation_index = np.arange(train, total, dtype=np.int64)


def train_board_matches(data, boards, side_to_move, chunk_rows: int = 1 << 22) -> set[int]:
    """Indices ``i`` whose (board, side to move) equals some train row's.

    ``boards`` are (M, 64) piece-code boards. This is the compact form of
    the held-out key check: equal Zobrist keys imply equal boards and side
    to move, so a position absent here is not a train key (castling and
    en-passant rights are ignored, which only makes the check stricter).
    """
    side_to_move = np.asarray(side_to_move, dtype=np.uint8)
    probe = encode_rows(boards, side_to_move, np.zeros(len(side_to_move)),
                        np.full(len(side_to_move), NO_RESULT), np.zeros(len(side_to_move)),
                        np.zeros(len(side_to_move)))
    wanted: dict[bytes, list[int]] = {}
    for index, row in enumerate(probe):
        wanted.setdefault(row[:24].tobytes() + bytes([row[26] & 1]), []).append(index)
    occupancy = np.unique(np.ascontiguousarray(probe[:, :8]).view("<u8")[:, 0])
    rows = data.arrays[ROWS_FILE]
    found: set[int] = set()
    if not len(occupancy):
        return found
    for start in range(0, data.train_count, chunk_rows):
        chunk = np.asarray(rows[start:min(start + chunk_rows, data.train_count)])
        keys = np.ascontiguousarray(chunk[:, :8]).view("<u8")[:, 0]
        position = np.minimum(np.searchsorted(occupancy, keys), len(occupancy) - 1)
        for row in chunk[np.flatnonzero(occupancy[position] == keys)]:
            found.update(wanted.get(row[:24].tobytes() + bytes([row[26] & 1]), ()))
    return found


def convert_packed(source: Path, output: Path, *, shuffle_seed: int | None = 0,
                   shuffle_buckets: int = DEFAULT_SHUFFLE_BUCKETS, chunk_rows: int = 1 << 21,
                   log=None) -> dict[str, object]:
    """Write the compact form of an existing (version 1) packed dataset.

    Rows are written train split first, then validation in row order. By
    default the train rows are pre-shuffled with ``shuffle_seed`` (the
    ``SHUFFLE_RULE`` over train ordinals, as ``import_binpack --compact``
    does); with ``shuffle_seed=None`` they keep row order, so training on the
    result visits the same positions in the same batches as the source.
    Targets are quantized to 1/32767; Zobrist keys are not kept (the source
    ``zobrist.npy`` hash stays in ``converted_from``).
    """
    from .packed import PACKED_VERSION, PackedDataset

    source, output = Path(source), Path(output)
    if output.exists():
        raise ValueError(f"{output} already exists")
    data = PackedDataset(source)
    if data.compact:
        raise ValueError(f"{source} is already compact")
    train, validation = (np.asarray(data.train_index), np.asarray(data.validation_index))
    for name, index in (("train", train), ("validation", validation)):
        if len(index) > 1 and not (np.diff(index) > 0).all():
            raise ValueError(f"{name}_index of {source} is not strictly increasing")
    staging = output.with_name(f".{output.name}.staging")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    log = log or (lambda line: None)
    try:
        total = len(train) + len(validation)
        rows = np.lib.format.open_memmap(staging / f"{ROWS_FILE}.npy", mode="w+",
                                         dtype=np.uint8, shape=(total, ROW_BYTES))
        written = 0
        shuffler = (None if shuffle_seed is None else
                    ShuffleWriter(staging / "shuffle-buckets", shuffle_seed, shuffle_buckets))
        for split, index in (("train", train), ("validation", validation)):
            if split == "validation" and shuffler is not None:
                written = shuffler.drain(rows)
                shuffler = None
            for start in range(0, len(index), chunk_rows):
                columns = data.rows(index[start:start + chunk_rows])
                encoded = encode_rows(columns["board"], columns["side_to_move"],
                                      columns["target"], columns["result"],
                                      columns["source"], columns["phase"])
                if split == "train" and shuffler is not None:
                    shuffler.append(encoded)
                else:
                    rows[written:written + len(encoded)] = encoded
                    written += len(encoded)
                log(f"converted {start + len(encoded)}/{len(index)} {split} rows")
        if shuffler is not None:
            written = shuffler.drain(rows)
        rows.flush()
        del rows
        manifest = data.manifest
        extra = {key: value for key, value in manifest.items()
                 if key not in {"manifest_version", "kind", "feature_layout_id",
                                "score_contract", "config", "config_sha256", "records",
                                "shards", "files"}}
        extra["converted_from"] = {
            "path": str(source.resolve()), "manifest_version": PACKED_VERSION,
            "manifest_sha256": data.manifest_sha256,
            "zobrist_sha256": manifest["files"]["zobrist"]["sha256"],
            "train_index_sha256": manifest["files"]["train_index"]["sha256"],
            "validation_index_sha256": manifest["files"]["validation_index"]["sha256"],
            "row_order": ("train_index rows (shuffled by train_order when shuffled), "
                          "then validation_index rows"),
        }
        return publish_compact(staging, output, train_rows=len(train),
                               contract=data.score_contract, config=manifest["config"],
                               shards=manifest["shards"],
                               input_rows=manifest["records"]["input"],
                               train_order=train_order_record(shuffle_seed, shuffle_buckets),
                               extra=extra)
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    convert = commands.add_parser("convert", help="convert a packed dataset to compact rows")
    convert.add_argument("source", type=Path, help="existing packed dataset directory")
    convert.add_argument("output", type=Path, help="new compact dataset directory")
    convert.add_argument("--shuffle-seed", type=int, default=0,
                         help="seed of the train-row pre-shuffle (default 0)")
    convert.add_argument("--shuffle-buckets", type=int, default=DEFAULT_SHUFFLE_BUCKETS,
                         help="temp bucket files for the pre-shuffle (power of two)")
    convert.add_argument("--no-shuffle", action="store_true",
                         help="keep the train rows in source order")
    args = parser.parse_args(argv)
    try:
        manifest = convert_packed(args.source, args.output,
                                  shuffle_seed=None if args.no_shuffle else args.shuffle_seed,
                                  shuffle_buckets=args.shuffle_buckets,
                                  log=lambda line: print(line, file=sys.stderr, flush=True))
    except (OSError, ValueError) as error:
        print(f"compact conversion failed: {error}", file=sys.stderr)
        return 1
    print(json.dumps(manifest["records"], indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["COMPACT_LAYOUT", "COMPACT_VERSION", "ROW_BYTES", "ROW_LAYOUT", "SHUFFLE_RULE",
           "ShuffleWriter", "chunked_epoch_plan", "convert_packed", "plan_row_ids",
           "shuffle_bucket_order", "shuffle_buckets_of", "train_order_record",
           "decode_boards", "decode_rows", "dequantize_target", "encode_rows",
           "publish_compact", "quantize_target", "train_board_matches", "validate_rows"]
