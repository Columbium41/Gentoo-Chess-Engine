"""Train the reference NNUE from a packed dataset (``training.nnue.packed``).

Batches are read by index from the memory-mapped columns and turned into
HalfKP ``embedding_bag`` inputs with NumPy, so no python-chess work happens
during training. Each epoch visits a seeded permutation of the train split
(optionally only its first ``--epoch-rows`` rows). With ``--result-weight w``,
train targets with a known game result become
``(1 - w) * teacher_target + w * result_stm``. Validation, and the fixed
train sample measured every epoch, always use the teacher target, so the two
are comparable and show whether the model can fit its own training data.

Checkpoints, the ``.latest`` resume state, and the ``.metrics.json`` sidecar
have the same structure as ``training.nnue.train``, so export, parity, and
the strength gate accept them unchanged.

A pre-shuffled compact dataset (``training.nnue.compact``, manifest
``train_order.shuffled``) is read in sequential chunks instead: each epoch
permutes ``--chunk-rows`` chunks, reads ``--buffer-chunks`` of them at a time
with one positional read each, shuffles the rows within that buffer, and
cuts batches (``compact.chunked_epoch_plan``). The config then records
``train_reading``. Other datasets keep the per-row random permutation.

``--architecture halfka_v3`` trains the weight format v3 network
(``model_v3.NnueModelV3``: HalfKAv2_hm bags from ``features_v3.halfka_bags``,
pairwise activation, weights clamped after every optimizer step); the config
then records ``"architecture": "halfka_v3"``. The default (``halfkp``) adds
nothing to the config and trains exactly as before.

``--init-checkpoint PATH`` starts from the weights of an existing checkpoint
(same architecture, feature count, widths and output buckets; the optimizer
starts fresh) and records its SHA-256 in the config. ``--quantization-aware``
(``halfka_v3`` only) trains through the exact integer forward of
``NnueModelV3`` (``set_quantization_aware``), so the training loss and the
validation metrics are those of the exported integer network. An initial
checkpoint with a factorizer is folded first (``fold_factorizer``) and
trained without one, because the exporter quantizes the folded rows; the
config then records ``"factorizer_folded": true`` and the transformer clamp
widens to the folded range [-4, 4]. Neither flag changes anything when absent.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import queue
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from ..artifacts import validate_artifact_paths
from ..run_record import build_run_record, continuation_differences
from .features_v3 import HALFKA_FEATURE_COUNT, halfka_bags
from .model import model_from_config, validate_training_architecture
from .model_v3 import (FC1_OUTPUTS, V3_ARCHITECTURE, NnueModelV3, fold_factorizer,
                       validate_v3_accumulator)
from .compact import COLUMN_SPECS as COMPACT_COLUMNS
from .compact import ROW_BYTES, ROWS_FILE, chunked_epoch_plan, decode_rows
from .packed import (NO_RESULT, PHASES, PackedDataset, halfkp_bags, output_buckets,
                     white_material)
from .spec import (ACCUMULATOR_SIZE, FEATURE_COUNT, HIDDEN_SIZE, MAX_OUTPUT_BUCKETS,
                   OUTPUT_BUCKET_FORMULA, SUPPORTED_ARCHITECTURES, describe_architectures,
                   validate_output_buckets)
from .train import (DEFAULT_DECISIVE_THRESHOLD, DEFAULT_DECISIVE_WEIGHT, _latest_path,
                    _metrics_path, _publish_torch_and_json, _publish_torch_payloads,
                    _training_loss)
from .validate import EVALUATION_GROUP_DEFINITIONS, METRIC_VERSION, metrics_report


DEFAULT_BATCH_SIZE = 4096
DEFAULT_TRAIN_SAMPLE_ROWS = 200_000
DEFAULT_LOADER_THREADS = 16
# Sequential reading of pre-shuffled compact datasets: 65536-row chunks
# (1.75 MiB) in shuffle buffers of 16 chunks (about 1M rows, 28 MiB).
DEFAULT_CHUNK_ROWS = 1 << 16
DEFAULT_BUFFER_CHUNKS = 16
DEVICES = ("cpu", "mps", "auto")
ARCHITECTURES = ("halfkp", V3_ARCHITECTURE)
LOG_EVERY_BATCHES = 500
PREFETCH_BATCHES = 3
TRAIN_COLUMNS = ("board", "side_to_move", "target", "result")
EVALUATION_COLUMNS = ("board", "side_to_move", "target", "source", "phase")


def _canonical_sha256(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def resolve_device(device: str) -> str:
    """Map ``cpu``/``mps``/``auto`` to the device training runs on."""
    if device not in DEVICES:
        raise ValueError(f"device must be one of {', '.join(DEVICES)}")
    available = torch.backends.mps.is_available()
    if device == "auto":
        return "mps" if available else "cpu"
    if device == "mps" and not available:
        raise ValueError("device mps is not available")
    return device


class RowReader:
    """Gather packed columns for a batch of row numbers with a thread pool.

    Returns exactly what ``PackedDataset.rows`` returns (rows in sorted order)
    for the requested columns. A dataset larger than the page cache is read
    by random page faults, which a single thread serves at about 10k rows/s;
    concurrent faults keep the SSD queue full (see ``training/README.md``).
    """

    def __init__(self, data: PackedDataset, threads: int):
        self.data = data
        self.threads = threads
        self.pool = ThreadPoolExecutor(threads) if threads > 1 else None
        self._fd = None

    def rows(self, index, names):
        index = np.sort(np.asarray(index, dtype=np.int64))
        if self.data.compact:
            return self._compact_rows(index, names)
        arrays = [self.data.arrays[name] for name in names]
        if self.pool is None or len(index) < 2 * self.threads:
            return {name: np.asarray(array[index]) for name, array in zip(names, arrays)}
        out = {name: np.empty((len(index), *array.shape[1:]), dtype=array.dtype)
               for name, array in zip(names, arrays)}

        def gather(part):
            for name, array in zip(names, arrays):
                out[name][part] = array[index[part]]

        bounds = np.linspace(0, len(index), self.threads + 1).astype(np.int64)
        list(self.pool.map(gather, (slice(start, end)
                                    for start, end in zip(bounds[:-1], bounds[1:]))))
        return out

    def _compact_rows(self, index, names):
        # Each thread gathers its share of the 28-byte rows and decodes them
        # into the same columns a version-1 dataset returns.
        array = self.data.arrays[ROWS_FILE]
        if self.pool is None or len(index) < 2 * self.threads:
            return decode_rows(np.asarray(array[index]), names)
        out = {name: np.empty((len(index), *COMPACT_COLUMNS[name][1]),
                              dtype=COMPACT_COLUMNS[name][0]) for name in names}

        def gather(part):
            for name, values in decode_rows(np.asarray(array[index[part]]), names).items():
                out[name][part] = values

        bounds = np.linspace(0, len(index), self.threads + 1).astype(np.int64)
        list(self.pool.map(gather, (slice(start, end)
                                    for start, end in zip(bounds[:-1], bounds[1:]))))
        return out

    def batch(self, index, names, buckets: int, halfka: bool):
        """``(columns, bag inputs)`` for one batch.

        Version 1 gathers the columns, then builds the bags (``_bag_inputs``)
        exactly as before. For a compact dataset every loader thread decodes
        its contiguous share of the sorted rows and builds that share's bags;
        concatenating the shares (with shifted offsets) gives the same
        tensors as building the bags for the whole batch at once.
        """
        index = np.sort(np.asarray(index, dtype=np.int64))
        if not self.data.compact or self.pool is None or len(index) < 2 * self.threads:
            columns = self.rows(index, names)
            return columns, _bag_inputs(columns, buckets, halfka)
        array = self.data.arrays[ROWS_FILE]
        return self._decode_batch(lambda part: np.asarray(array[index[part]]), len(index),
                                  names, buckets, halfka)

    def raw_batch(self, raw, names, buckets: int, halfka: bool):
        """``(columns, bag inputs)`` for compact rows already in memory."""
        if self.pool is None or len(raw) < 2 * self.threads:
            columns = decode_rows(raw, names)
            return columns, _bag_inputs(columns, buckets, halfka)
        return self._decode_batch(lambda part: raw[part], len(raw), names, buckets, halfka)

    def read_ranges(self, ranges) -> np.ndarray:
        """Compact rows of the ``(start, end)`` row ranges, read sequentially.

        Each range is one positional ``pread`` of the rows file (one loader
        thread per range), not a page fault per row.
        """
        array = self.data.arrays[ROWS_FILE]
        if self._fd is None:
            self._fd = os.open(array.filename, os.O_RDONLY)
        sizes = [end - start for start, end in ranges]
        out = np.empty((sum(sizes), ROW_BYTES), dtype=np.uint8)
        offsets = np.concatenate(([0], np.cumsum(sizes)))

        def read(item):
            (start, end), row = item
            view = memoryview(out[row:row + end - start].reshape(-1))
            position = array.offset + start * ROW_BYTES
            while len(view):
                count = os.preadv(self._fd, [view], position)
                if count <= 0:
                    raise OSError("short read of the compact rows file")
                view, position = view[count:], position + count

        items = list(zip(ranges, offsets[:-1].tolist()))
        if self.pool is None:
            for item in items:
                read(item)
        else:
            list(self.pool.map(read, items))
        return out

    def chunked_batches(self, plan, batch_size: int):
        """Raw train batches of a ``chunked_epoch_plan`` (pre-shuffled compact data).

        Reads each buffer's chunks, permutes the buffer's rows by its seed,
        keeps ``take`` rows, and cuts batches; a partial batch carries over
        into the next buffer, and the epoch's last batch may be short.
        """
        pending = np.empty((0, ROW_BYTES), dtype=np.uint8)
        for ranges, seed, take in plan:
            raw = self.read_ranges(ranges)
            raw = raw[np.random.default_rng(seed).permutation(len(raw))[:take]]
            pending = np.concatenate((pending, raw)) if len(pending) else raw
            start = 0
            while len(pending) - start >= batch_size:
                yield pending[start:start + batch_size]
                start += batch_size
            pending = pending[start:]
        if len(pending):
            yield pending

    def _decode_batch(self, gather, count: int, names, buckets: int, halfka: bool):
        def work(part):
            columns = decode_rows(gather(part), names)
            return columns, _bag_arrays(columns, buckets, halfka)

        bounds = np.linspace(0, count, self.threads + 1).astype(np.int64)
        parts = list(self.pool.map(work, (slice(start, end)
                                          for start, end in zip(bounds[:-1], bounds[1:]))))
        columns = {name: np.concatenate([part[0][name] for part in parts]) for name in names}
        bags = [part[1] for part in parts]
        shifts = np.cumsum([0, *(len(white) for white, *_ in bags[:-1])])
        white = np.concatenate([bag[0] for bag in bags])
        black = np.concatenate([bag[1] for bag in bags])
        offsets = np.concatenate([bag[2] + shift for bag, shift in zip(bags, shifts)])
        routed = None if bags[0][4] is None else np.concatenate([bag[4] for bag in bags])
        return columns, _bag_tensors(white, black, offsets, columns["side_to_move"], routed)

    def close(self):
        if self.pool is not None:
            self.pool.shutdown()
        if self._fd is not None:
            os.close(self._fd)
            self._fd = None


def _prefetch(items, depth: int = PREFETCH_BATCHES):
    """Yield ``items`` while a background thread computes up to ``depth`` ahead."""
    ready: queue.Queue = queue.Queue(depth)
    stop = threading.Event()
    done = object()

    def produce():
        try:
            for item in items:
                while not stop.is_set():
                    try:
                        ready.put(item, timeout=0.1)
                        break
                    except queue.Full:
                        pass
                if stop.is_set():
                    return
            ready.put(done)
        except BaseException as error:  # re-raised in the consumer
            ready.put(error)

    worker = threading.Thread(target=produce, daemon=True)
    worker.start()
    try:
        while True:
            item = ready.get()
            if item is done:
                return
            if isinstance(item, BaseException):
                raise item
            yield item
    finally:
        stop.set()
        while worker.is_alive():
            try:
                ready.get(timeout=0.1)
            except queue.Empty:
                pass
        worker.join()


def _bag_arrays(columns, buckets: int, halfka: bool = False):
    """NumPy ``(white, black, offsets, side_to_move, buckets or None)`` bag inputs."""
    white, black, offsets = (halfka_bags if halfka else halfkp_bags)(columns["board"])
    # Each row is routed through the stack of its material bucket.
    routed = output_buckets(columns["board"], buckets) if buckets > 1 else None
    return white, black, offsets, columns["side_to_move"], routed


def _bag_tensors(white, black, offsets, side_to_move, routed):
    return (torch.from_numpy(white), torch.from_numpy(black), torch.from_numpy(offsets),
            torch.from_numpy(side_to_move.astype(bool)),
            None if routed is None else torch.from_numpy(routed))


def _bag_inputs(columns, buckets: int, halfka: bool = False):
    """CPU tensors for ``NnueModel.forward_bags`` from packed board columns.

    With ``halfka`` the bags are HalfKAv2_hm (``NnueModelV3``).
    """
    return _bag_tensors(*_bag_arrays(columns, buckets, halfka))


def _forward(model, inputs):
    device = next(model.parameters()).device
    if device.type != "cpu":
        inputs = tuple(None if value is None else value.to(device, non_blocking=True)
                       for value in inputs)
    return model.forward_bags(*inputs).flatten()


def _cpu_state(value):
    """A copy of a (nested) state dict with every tensor on the CPU."""
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: _cpu_state(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_cpu_state(item) for item in value]
    return value


def blended_targets(targets, results, weight: float):
    """Blend teacher targets toward known game results; unknown results keep the target."""
    targets = np.asarray(targets, dtype=np.float32)
    if not weight:
        return targets
    results = np.asarray(results)
    known = results != NO_RESULT
    mixed = (1.0 - weight) * targets + weight * results.astype(np.float32)
    return np.clip(np.where(known, mixed, targets), -1.0, 1.0).astype(np.float32)


def evaluate_packed(model, data: PackedDataset, index, batch_size: int,
                    reader: RowReader | None = None) -> dict:
    """Metric-v2 report (the ``validate_model`` schema) on teacher targets.

    Predictions are float32 on the model's device; the metrics accumulate in
    Python floats, so CPU and mps reports are computed the same way.
    """
    model.eval()
    reader = reader or RowReader(data, 1)

    def batches():
        for start in range(0, len(index), batch_size):
            yield reader.batch(index[start:start + batch_size], EVALUATION_COLUMNS,
                               model.output_buckets, isinstance(model, NnueModelV3))

    def rows():
        with torch.no_grad():
            for columns, inputs in _prefetch(batches()):
                predictions = _forward(model, inputs).cpu().tolist()
                yield from zip(predictions, columns["target"].tolist(),
                               map(str, columns["source"].tolist()),
                               (PHASES[value] for value in columns["phase"].tolist()),
                               map(bool, columns["side_to_move"].tolist()),
                               white_material(columns["board"]).tolist())

    return metrics_report(rows())


INIT_MATCH_KEYS = ("architecture", "feature_count", "accumulator_size", "hidden_size",
                   "output_buckets")


def load_init_state(path: Path, config: dict, *, quantization_aware: bool):
    """Model state of ``path`` for a run with ``config``; returns ``(state, folded)``.

    The architecture, feature count, widths and output buckets must match. For
    quantization-aware training a factorizer is folded into the transformer.
    """
    saved = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(saved, dict) or "config" not in saved or "model_state_dict" not in saved:
        raise ValueError(f"init checkpoint {path} is not a training checkpoint")
    source = saved["config"]
    defaults = {"output_buckets": 1}
    mismatched = [f"{key} {source.get(key, defaults.get(key))!r} != "
                  f"{config.get(key, defaults.get(key))!r}"
                  for key in INIT_MATCH_KEYS
                  if source.get(key, defaults.get(key)) != config.get(key, defaults.get(key))]
    if mismatched:
        raise ValueError("init checkpoint does not match this run: " + "; ".join(mismatched))
    state = dict(saved["model_state_dict"])
    has_factorizer = "factor_transformer.weight" in state
    if quantization_aware and has_factorizer:
        return fold_factorizer(state), True
    if has_factorizer != bool(config.get("factorizer", False)):
        raise ValueError("init checkpoint " + ("has" if has_factorizer else "has no")
                         + " factorizer; " + ("pass" if has_factorizer else "drop")
                         + " --factorizer")
    # A transformer folded earlier keeps the folded clamp range.
    return state, bool(source.get("factorizer_folded", False))


def train_packed(dataset: Path, checkpoint: Path, *, epochs: int,
                 batch_size: int = DEFAULT_BATCH_SIZE, learning_rate: float = 0.001,
                 seed: int = 0, accumulator_size: int = ACCUMULATOR_SIZE,
                 hidden_size: int = HIDDEN_SIZE, result_weight: float = 0.0,
                 decisive_threshold: float = DEFAULT_DECISIVE_THRESHOLD,
                 decisive_weight: float = DEFAULT_DECISIVE_WEIGHT,
                 selection_metric: str = "mse", epoch_rows: int | None = None,
                 train_sample_rows: int = DEFAULT_TRAIN_SAMPLE_ROWS,
                 patience: int | None = None, tied_perspectives: bool = False,
                 factorizer: bool = False, weight_decay: float = 0.0,
                 lr_decay: float = 1.0, output_buckets: int = 1, resume: bool = False,
                 new_experiment: bool = False, allow_fixture: bool = False,
                 device: str = "cpu", loader_threads: int = DEFAULT_LOADER_THREADS,
                 chunk_rows: int = DEFAULT_CHUNK_ROWS,
                 buffer_chunks: int = DEFAULT_BUFFER_CHUNKS,
                 architecture: str = "halfkp", init_checkpoint: Path | None = None,
                 quantization_aware: bool = False,
                 invocation: list[str] | None = None, log=None):
    """Train through ``epochs`` epochs, keeping the lowest validation metric.

    ``architecture="halfka_v3"`` trains ``NnueModelV3`` (``hidden_size`` must
    be 32, the fc1 width; tied perspectives do not apply). ``init_checkpoint``
    and ``quantization_aware`` are described in the module docstring.
    """
    for name, value in (("epochs", epochs), ("batch_size", batch_size),
                        ("train_sample_rows", train_sample_rows),
                        ("loader_threads", loader_threads), ("chunk_rows", chunk_rows),
                        ("buffer_chunks", buffer_chunks)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if epoch_rows is not None and (isinstance(epoch_rows, bool) or not isinstance(epoch_rows, int)
                                   or epoch_rows < 1):
        raise ValueError("epoch_rows must be a positive integer")
    if patience is not None and (isinstance(patience, bool) or not isinstance(patience, int)
                                 or patience < 1):
        raise ValueError("patience must be a positive integer")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    if architecture not in ARCHITECTURES:
        raise ValueError(f"architecture must be one of {', '.join(ARCHITECTURES)}")
    halfka = architecture == V3_ARCHITECTURE
    if halfka:
        validate_v3_accumulator(accumulator_size)
        if hidden_size != FC1_OUTPUTS:
            raise ValueError("halfka_v3 hidden_size must be 32")
        if tied_perspectives:
            raise ValueError("halfka_v3 always shares one transformer; drop tied_perspectives")
        fixture_only = False
    else:
        fixture_only = validate_training_architecture(accumulator_size, hidden_size,
                                                      allow_fixture=allow_fixture)
    if quantization_aware:
        if not halfka:
            raise ValueError("quantization_aware needs architecture halfka_v3")
        if factorizer:
            raise ValueError("quantization-aware training uses the folded transformer; "
                             "drop factorizer (an init checkpoint's factorizer is folded)")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be finite and positive")
    if not math.isfinite(weight_decay) or weight_decay < 0:
        raise ValueError("weight_decay must be finite and non-negative")
    if not math.isfinite(lr_decay) or not 0.0 < lr_decay <= 1.0:
        raise ValueError("lr_decay must be in (0, 1]")
    if not math.isfinite(result_weight) or not 0.0 <= result_weight <= 1.0:
        raise ValueError("result_weight must be in [0, 1]")
    if not math.isfinite(decisive_threshold) or not 0.0 < decisive_threshold <= 1.0:
        raise ValueError("decisive_threshold must be finite and in (0, 1]")
    if not math.isfinite(decisive_weight) or decisive_weight < 1.0:
        raise ValueError("decisive_weight must be finite and at least 1")
    if selection_metric not in {"mse", "mae"}:
        raise ValueError("selection_metric must be mse or mae")
    validate_output_buckets(output_buckets)
    device = resolve_device(device)
    log = log or (lambda line: None)

    dataset = Path(dataset).expanduser().resolve(strict=False)
    checkpoint = Path(checkpoint).expanduser().resolve(strict=False)
    latest, metrics_path = _latest_path(checkpoint), _metrics_path(checkpoint)
    data = PackedDataset(dataset)
    validate_artifact_paths(
        (data.manifest_path, *(data.directory / entry["path"]
                               for entry in data.manifest["files"].values())),
        (checkpoint, latest, metrics_path))
    manifest_hash = data.manifest_sha256
    target_scale = float(data.score_contract["target_scale"])
    split_proof = {"proof_method": "packed-manifest", "manifest_sha256": manifest_hash,
                   "score_contract": data.score_contract, "target_scale": target_scale,
                   "train_records": data.train_count,
                   "validation_records": int(len(data.validation_index))}

    config = {"seed": seed, "batch_size": batch_size, "learning_rate": learning_rate,
              "feature_count": HALFKA_FEATURE_COUNT if halfka else FEATURE_COUNT,
              "accumulator_size": accumulator_size,
              "hidden_size": hidden_size, "decisive_threshold": decisive_threshold,
              "decisive_weight": decisive_weight, "dataset_target_scale": target_scale,
              "selection_metric": selection_metric, "ordering": "seeded_permutation",
              "patience": patience,
              "dataset_format": "packed-compact-v1" if data.compact else "packed-v1",
              "result_weight": result_weight, "epoch_rows": epoch_rows,
              "train_sample_rows": train_sample_rows}
    if data.pre_shuffled:
        # Pre-shuffled compact data is read in shuffled sequential chunks.
        config["train_reading"] = {"method": "chunked_sequential", "chunk_rows": chunk_rows,
                                   "buffer_chunks": buffer_chunks}
    if halfka:
        # Absent for HalfKP, so v1/v2 configs are unchanged.
        config["architecture"] = V3_ARCHITECTURE
    if fixture_only:
        config["fixture_only"] = True
    if tied_perspectives:
        config["tied_perspectives"] = True
    if factorizer:
        config["factorizer"] = True
    if weight_decay:
        config["weight_decay"] = weight_decay
    if lr_decay != 1.0:
        config["lr_decay"] = lr_decay
    if output_buckets != 1:
        # Absent for one bucket, so single-bucket configs are unchanged.
        config["output_buckets"] = output_buckets
        config["output_bucket_formula"] = OUTPUT_BUCKET_FORMULA
    if device != "cpu":
        # Absent for the CPU, so CPU configs (and their resume checks) are unchanged.
        config["device"] = device
    init_state = None
    if init_checkpoint is not None:
        # Absent without an initial checkpoint, so other configs are unchanged.
        init_checkpoint = Path(init_checkpoint).expanduser().resolve(strict=False)
        init_state, folded = load_init_state(init_checkpoint, config,
                                             quantization_aware=quantization_aware)
        config["init_checkpoint_sha256"] = _sha256_file(init_checkpoint)
        if folded:
            config["factorizer_folded"] = True
    if quantization_aware:
        config["quantization_aware"] = True
    config_hash = _canonical_sha256(config)
    validation_hash = data.validation_sha256()
    evaluation_config = {"batch_size": batch_size, "metric_version": METRIC_VERSION,
                         "group_definitions": EVALUATION_GROUP_DEFINITIONS}
    evaluation_hash = _canonical_sha256(evaluation_config)
    # A fixed train sample, drawn independently of the epoch order, measures fit.
    sample = np.sort(data.train_sample(np.random.default_rng([seed, 1]),
                                       min(train_sample_rows, data.train_count)))

    previous_rng = torch.get_rng_state()
    previous_deterministic = torch.are_deterministic_algorithms_enabled()
    reader = RowReader(data, loader_threads)
    try:
        # The mps embedding_bag backward accumulates with atomic adds and has no
        # deterministic implementation, so mps runs are reproducible only to
        # float32 rounding; CPU runs stay bit-for-bit deterministic.
        torch.use_deterministic_algorithms(device == "cpu")
        torch.manual_seed(seed)
        # Initial weights always come from the CPU generator, so every device
        # starts from the same network.
        with torch.device("cpu"):
            model = model_from_config(config)
        if init_state is not None:
            try:
                model.load_state_dict(init_state)
            except RuntimeError as error:
                raise ValueError(f"init checkpoint state does not fit the model: {error}") \
                    from error
        model = model.to(device=device, dtype=torch.float32)
        clamp_weights = getattr(model, "clamp_weights", None)
        # The fused kernel is several times faster on mps; the CPU keeps the
        # original implementation so its results are unchanged.
        fused = {"fused": True} if device != "cpu" else {}
        optimizer = (torch.optim.AdamW(model.parameters(), lr=learning_rate,
                                       weight_decay=weight_decay, **fused) if weight_decay
                     else torch.optim.Adam(model.parameters(), lr=learning_rate, **fused))
        order_rng = np.random.default_rng([seed, 0])
        start_epoch, history = 0, []
        best_epoch, best_score, stale_epochs = 0, math.inf, 0
        resume_info = saved = None
        if resume:
            resume_path = latest if latest.exists() else checkpoint
            parent_hash = _sha256_file(resume_path)
            saved = torch.load(resume_path, map_location="cpu", weights_only=False)
            if saved["config"] != config or saved["dataset_manifest_sha256"] != manifest_hash:
                raise ValueError("checkpoint configuration or dataset manifest mismatch")
            start_epoch = saved["epoch"]
            if start_epoch > epochs:
                raise ValueError("checkpoint epoch exceeds requested epochs")
            model.load_state_dict(saved["model_state_dict"])
            optimizer.load_state_dict(saved["optimizer_state_dict"])
            torch.set_rng_state(saved["torch_rng_state"])
            order_rng.bit_generator.state = saved["shuffle_rng_state"]
            history = saved.get("history", [])
            best_epoch = saved.get("best_epoch", 0)
            best_score = saved.get("best_score", math.inf)
            stale_epochs = saved.get("stale_epochs", 0)
            resume_info = {"parent_checkpoint_path": str(resume_path),
                           "parent_checkpoint_sha256": parent_hash,
                           "start_epoch": start_epoch}

        code_dir = Path(__file__).parent
        run_record = build_run_record(
            tool="training.nnue.train_packed", config=config, seed=seed,
            invocation=invocation if invocation is not None else [],
            invocation_source="captured" if invocation is not None else "reconstructed",
            input_paths={"dataset_manifest": data.manifest_path,
                         **({"init_checkpoint": init_checkpoint}
                            if init_checkpoint is not None else {})},
            code_paths=(Path(__file__), *(code_dir / name for name in (
                "packed.py", "model.py", "validate.py", "train.py", "manifest.py",
                "features.py", "spec.py", "dataset.py",
                *(("model_v3.py", "features_v3.py") if halfka else ()))),
                code_dir.parent / "run_record.py", code_dir.parent / "artifacts.py"),
            resume=resume_info)
        if resume_info is not None:
            parent_record = saved.get("metadata", {}).get("run_record")
            differences = continuation_differences(parent_record, run_record)
            if differences and not new_experiment:
                raise ValueError("incompatible continuation (pass --new-experiment to "
                                 "declare a new experiment): " + "; ".join(differences))
            resume_info.update({
                "continuation": "new_experiment" if differences else "same_environment",
                "differences": differences,
                "parent_resume": (parent_record.get("resume")
                                  if isinstance(parent_record, dict) else None)})
            run_record["resume"] = resume_info

        def identity(epoch: int) -> dict:
            return {"config_sha256": config_hash,
                    "validation_dataset_sha256": validation_hash,
                    "count": split_proof["validation_records"],
                    "metric_version": METRIC_VERSION,
                    "evaluation_config": evaluation_config,
                    "evaluation_config_sha256": evaluation_hash, "epoch": epoch}

        def payload(epoch: int, *, is_selected: bool) -> dict:
            metadata = {"dataset_manifest": {"path": str(data.manifest_path),
                                             "sha256": manifest_hash,
                                             "verification": "verified_local"},
                        "dataset_target_scale": target_scale,
                        "dataset_score_contract": data.score_contract,
                        "validation_identity": identity(best_epoch if is_selected else epoch),
                        "run_record": run_record}
            if is_selected:
                metadata["selection"] = {
                    "epoch": best_epoch, "criterion": selection_metric,
                    "ordering": config["ordering"], "stopping": {"patience": patience},
                    "history": history}
            model_state, optimizer_state = model.state_dict(), optimizer.state_dict()
            if device != "cpu":
                # Checkpoints hold CPU tensors on every device, so export,
                # parity, and resume load them exactly as before.
                model_state, optimizer_state = _cpu_state(model_state), _cpu_state(
                    optimizer_state)
            return {"epoch": epoch, "config": config,
                    "dataset_manifest_sha256": manifest_hash,
                    "model_state_dict": model_state,
                    "optimizer_state_dict": optimizer_state,
                    "torch_rng_state": torch.get_rng_state(),
                    "shuffle_rng_state": order_rng.bit_generator.state,
                    "history": history, "best_epoch": best_epoch, "best_score": best_score,
                    "stale_epochs": stale_epochs, "split_proof": split_proof,
                    "metadata": metadata}

        remaining = (range(start_epoch + 1, epochs + 1)
                     if patience is None or stale_epochs < patience else ())
        for epoch in remaining:
            model.train()
            # Derived from the epoch alone, so a resumed run uses the same rate.
            epoch_lr = learning_rate * lr_decay ** (epoch - 1)
            for group in optimizer.param_groups:
                group["lr"] = epoch_lr
            if data.pre_shuffled:
                # Every random draw happens here, before the prefetch thread
                # starts, so the generator state saved below is exact.
                plan = chunked_epoch_plan(data.train_count, order_rng, chunk_rows,
                                          buffer_chunks, epoch_rows)
                epoch_total = sum(take for _, _, take in plan)
            else:
                order = data.train_permutation(order_rng)
                if epoch_rows is not None:
                    order = order[:epoch_rows]
                epoch_total = len(order)
            loss_sum, batches, started = 0.0, 0, time.monotonic()

            def train_batches():
                # Runs in the prefetch thread: row gather and feature building
                # overlap the previous batch's forward and backward passes.
                if data.pre_shuffled:
                    start = 0
                    for raw in reader.chunked_batches(plan, batch_size):
                        columns, inputs = reader.raw_batch(raw, TRAIN_COLUMNS, output_buckets,
                                                           halfka)
                        yield start, inputs, torch.from_numpy(blended_targets(
                            columns["target"], columns["result"], result_weight))
                        start += len(raw)
                    return
                for start in range(0, len(order), batch_size):
                    columns, inputs = reader.batch(order[start:start + batch_size],
                                                   TRAIN_COLUMNS, output_buckets, halfka)
                    yield start, inputs, torch.from_numpy(
                        blended_targets(columns["target"], columns["result"], result_weight))

            for start, inputs, targets in _prefetch(train_batches()):
                if device != "cpu":
                    targets = targets.to(device, non_blocking=True)
                optimizer.zero_grad()
                loss = _training_loss(_forward(model, inputs), targets,
                                      decisive_threshold=decisive_threshold,
                                      decisive_weight=decisive_weight)
                loss.backward()
                optimizer.step()
                if clamp_weights is not None:
                    clamp_weights()
                loss_sum += loss.item()
                batches += 1
                if batches % LOG_EVERY_BATCHES == 0:
                    rows = min(start + batch_size, epoch_total)
                    log(f"epoch {epoch}: {rows}/{epoch_total} rows, "
                        f"mean loss {loss_sum / batches:.5f}, "
                        f"{rows / (time.monotonic() - started):.0f} rows/s")
            validation_metrics = evaluate_packed(model, data, data.validation_index, batch_size,
                                                 reader)
            sample_metrics = evaluate_packed(model, data, sample, batch_size, reader)
            metric = float(validation_metrics[selection_metric])
            if not math.isfinite(metric):
                raise ValueError("validation selection metric must be finite")
            history.append({
                "epoch": epoch, "validation": validation_metrics, "train_sample": sample_metrics,
                "training_objective": {"rows": int(epoch_total), "batches": batches,
                                       "learning_rate": epoch_lr,
                                       "mean_batch_loss": loss_sum / batches,
                                       "seconds": time.monotonic() - started}})
            log(f"epoch {epoch}: validation mse {validation_metrics['mse']:.5f} "
                f"(zero baseline {validation_metrics['zero_baseline']['mse']:.5f}), "
                f"train-sample mse {sample_metrics['mse']:.5f} "
                f"(zero baseline {sample_metrics['zero_baseline']['mse']:.5f})")
            improved = metric < best_score
            if improved:
                best_score, best_epoch, stale_epochs = metric, epoch, 0
            else:
                stale_epochs += 1
            saves = {latest: payload(epoch, is_selected=False)}
            if improved:
                saves[checkpoint] = payload(epoch, is_selected=True)
            _publish_torch_payloads(saves)
            if patience is not None and stale_epochs >= patience:
                break

        if best_epoch == 0:
            raise ValueError("training completed without a selected checkpoint")
        best = torch.load(checkpoint, map_location="cpu", weights_only=False)
        best["metadata"]["selection"] = {
            "epoch": best_epoch, "criterion": selection_metric,
            "ordering": config["ordering"],
            "stopping": {"patience": patience, "epochs_run": len(history),
                         "stopped_by_patience": (patience is not None
                                                 and stale_epochs >= patience)},
            "history": history}
        selected = next(entry for entry in history if entry["epoch"] == best_epoch)
        external_metrics = {"checkpoint_sha256": "", "config_sha256": config_hash,
                            "dataset_manifest_sha256": manifest_hash,
                            "validation_dataset_sha256": validation_hash,
                            "count": split_proof["validation_records"],
                            "metric_version": METRIC_VERSION,
                            "evaluation_config": evaluation_config,
                            "evaluation_config_sha256": evaluation_hash,
                            "epoch": best_epoch, "selection_metric": selection_metric,
                            "metrics": selected["validation"]}
        checkpoint_hash = _publish_torch_and_json(best, external_metrics,
                                                 checkpoint, metrics_path)
        return {"metric_version": METRIC_VERSION, "epoch": best_epoch, "seed": seed,
                "dataset_manifest_sha256": manifest_hash, "split_proof": split_proof,
                "selection_metric": selection_metric, "history": history,
                "train_sample": selected["train_sample"],
                "validation": selected["validation"],
                "checkpoint_sha256": checkpoint_hash, "metrics_path": str(metrics_path)}
    finally:
        reader.close()
        torch.set_rng_state(previous_rng)
        torch.use_deterministic_algorithms(previous_deterministic)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset", type=Path, help="packed dataset directory")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--architecture", choices=ARCHITECTURES, default="halfkp",
                        help="halfkp (v1/v2 networks, default) or halfka_v3 (weight "
                             "format v3: HalfKAv2_hm, pairwise, int8 stack)")
    parser.add_argument("--accumulator-size", type=int, choices=(64, 256, 512, 1024),
                        default=256)
    parser.add_argument("--hidden-size", type=int, choices=(16, 32), default=32)
    parser.add_argument("--result-weight", type=float, default=0.0,
                        help="blend train targets toward the game result by this weight")
    parser.add_argument("--epoch-rows", type=int,
                        help="train on only this many permuted rows per epoch")
    parser.add_argument("--train-sample-rows", type=int, default=DEFAULT_TRAIN_SAMPLE_ROWS)
    parser.add_argument("--selection-metric", choices=("mse", "mae"), default="mse")
    parser.add_argument("--patience", type=int)
    parser.add_argument("--decisive-threshold", type=float, default=DEFAULT_DECISIVE_THRESHOLD)
    parser.add_argument("--decisive-weight", type=float, default=DEFAULT_DECISIVE_WEIGHT)
    parser.add_argument("--tied-perspectives", action="store_true")
    parser.add_argument("--factorizer", action="store_true")
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--lr-decay", type=float, default=1.0,
                        help="multiply the learning rate by this factor after every epoch")
    parser.add_argument("--output-buckets", type=int, default=1,
                        choices=range(1, MAX_OUTPUT_BUCKETS + 1), metavar="N",
                        help="replicate the dense stack per material bucket "
                             f"(1 to {MAX_OUTPUT_BUCKETS}; 1 = single v1 stack); "
                             f"bucket = {OUTPUT_BUCKET_FORMULA}")
    parser.add_argument("--device", choices=DEVICES, default="cpu",
                        help="train on the CPU (default), the Apple GPU (mps), or mps "
                             "when available (auto)")
    parser.add_argument("--loader-threads", type=int, default=DEFAULT_LOADER_THREADS,
                        help="threads that gather each batch's rows from the memory-mapped "
                             "columns (results do not depend on it)")
    parser.add_argument("--chunk-rows", type=int, default=DEFAULT_CHUNK_ROWS,
                        help="pre-shuffled compact data: rows per sequential read chunk")
    parser.add_argument("--buffer-chunks", type=int, default=DEFAULT_BUFFER_CHUNKS,
                        help="pre-shuffled compact data: chunks shuffled together per buffer")
    parser.add_argument("--init-checkpoint", type=Path,
                        help="start from this checkpoint's weights (same architecture, "
                             "widths and output buckets; fresh optimizer)")
    parser.add_argument("--quantization-aware", action="store_true",
                        help="halfka_v3 only: train through the exact integer forward "
                             "(straight-through rounding); a factorizer in the init "
                             "checkpoint is folded")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--new-experiment", action="store_true")
    args = parser.parse_args(argv)
    if (args.architecture == "halfkp"
            and (args.accumulator_size, args.hidden_size) not in SUPPORTED_ARCHITECTURES):
        print(f"training failed: supported dimensions are {describe_architectures()}",
              file=sys.stderr)
        return 2
    try:
        report = train_packed(
            args.dataset, args.checkpoint, epochs=args.epochs, batch_size=args.batch_size,
            learning_rate=args.learning_rate, seed=args.seed,
            accumulator_size=args.accumulator_size, hidden_size=args.hidden_size,
            result_weight=args.result_weight, epoch_rows=args.epoch_rows,
            train_sample_rows=args.train_sample_rows,
            selection_metric=args.selection_metric, patience=args.patience,
            decisive_threshold=args.decisive_threshold,
            decisive_weight=args.decisive_weight,
            tied_perspectives=args.tied_perspectives, factorizer=args.factorizer,
            weight_decay=args.weight_decay, lr_decay=args.lr_decay,
            output_buckets=args.output_buckets, resume=args.resume,
            new_experiment=args.new_experiment, device=args.device,
            loader_threads=args.loader_threads, chunk_rows=args.chunk_rows,
            buffer_chunks=args.buffer_chunks, architecture=args.architecture,
            init_checkpoint=args.init_checkpoint, quantization_aware=args.quantization_aware,
            invocation=list(sys.argv if argv is None else [sys.argv[0], *argv]),
            log=lambda line: print(line, file=sys.stderr, flush=True))
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"training failed: {error}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
