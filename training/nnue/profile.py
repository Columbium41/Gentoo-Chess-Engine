"""Compare reference and EmbeddingBag CPU training workloads in fresh processes."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import platform
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import MethodType

import torch

from ..run_record import build_run_record
from .model import NnueModel
from .spec import FEATURE_COUNT, SUPPORTED_ARCHITECTURES, describe_architectures
from .validate import _examples, _predictions
from .format import quantize


MAX_SAMPLE_COUNT = 16384
PROFILE_TRANSFORMER_SCALE = 0.001
PROFILE_DENSE_SCALE = 0.001
PROFILE_OUTPUT_SCALE = 100.0
FINAL_PARAMETER_TOLERANCE = 1e-5
EVALUATION_PREDICTION_TOLERANCE = 1e-5
EXPORTED_PARAMETER_LSB_TOLERANCE = 1
_PROFILE_CODE_PATHS = (
    Path(__file__), Path(__file__).with_name("model.py"),
    Path(__file__).with_name("validate.py"), Path(__file__).with_name("features.py"),
    Path(__file__).with_name("dataset.py"),
    Path(__file__).with_name("sample_positions.py"),
    Path(__file__).with_name("spec.py"), Path(__file__).parents[1] / "teacher.py",
    Path(__file__).parents[1] / "run_record.py",
    Path(__file__).parents[1] / "artifacts.py", Path(__file__).with_name("format.py"),
    Path(__file__).with_name("export.py"),
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _peak_rss_bytes() -> int:
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(value if platform.system() == "Darwin" else value * 1024)


def _load_examples(path: Path, count: int, batch_size: int):
    return list(itertools.islice(
        (example for batch in _examples(path, batch_size) for example in batch), count
    ))


def _legacy_accumulate(self, transformer, bias, features: object):
    self._legacy_accumulate_calls += 1
    rows = []
    for active in self._feature_batch(features):
        if active:
            indices = torch.tensor(active, dtype=torch.long,
                                   device=transformer.weight.device)
            value = transformer(indices).sum(dim=0)
        else:
            value = torch.zeros_like(bias)
        rows.append(value + bias)
    return self._clipped_relu(torch.stack(rows))


def _worker(args) -> int:
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(args.seed)
    path = args.dataset.expanduser().resolve(strict=True)
    started = time.perf_counter()
    examples = _load_examples(path, args.sample_count, args.batch_size)
    feature_seconds = time.perf_counter() - started
    if not examples:
        raise ValueError("profile dataset contains no positions")
    batches = [examples[index:index + args.batch_size]
               for index in range(0, len(examples), args.batch_size)]
    model = NnueModel(FEATURE_COUNT, args.accumulator_size, args.hidden_size)
    model._legacy_accumulate_calls = 0
    if args.mode == "legacy":
        model._accumulate = MethodType(_legacy_accumulate, model)
    model = model.to(device="cpu", dtype=torch.float32)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    first_predictions = first_gradients = first_parameters = None
    started = time.perf_counter()
    for step, batch in enumerate(batches):
        targets = torch.tensor([example[3] for example in batch], dtype=torch.float32)
        optimizer.zero_grad()
        predictions = _predictions(model, batch)
        loss = torch.mean((predictions - targets) ** 2)
        if not torch.isfinite(loss):
            raise ValueError("profile loss must be finite")
        loss.backward()
        if step == 0:
            first_predictions = predictions.detach().clone()
            first_gradients = {name: parameter.grad.detach().clone()
                               for name, parameter in model.named_parameters()
                               if parameter.grad is not None}
        optimizer.step()
        if step == 0:
            first_parameters = {name: value.detach().clone()
                                for name, value in model.state_dict().items()}
    workload_seconds = time.perf_counter() - started
    final_parameters = {name: value.detach().clone()
                        for name, value in model.state_dict().items()}
    config = {"dataset_sha256": _sha256(path), "sample_count": len(examples),
              "batch_size": args.batch_size,
              "architecture": [args.accumulator_size, args.hidden_size],
              "learning_rate": args.learning_rate, "seed": args.seed,
              "threads": args.threads, "workload": "one streamed epoch; Adam update per batch"}
    record = build_run_record(
        tool="training.nnue.profile", config=config, seed=args.seed,
        invocation=sys.argv, invocation_source="captured",
        input_paths={"dataset": path},
        code_paths=_PROFILE_CODE_PATHS)
    torch.save({"predictions": first_predictions, "gradients": first_gradients,
                "parameters": first_parameters,
                "final_parameters": final_parameters}, args.output)
    print(json.dumps({"mode": args.mode, "sample_count": len(examples),
                      "feature_seconds": feature_seconds,
                      "workload_seconds": workload_seconds,
                      "samples_per_second": len(examples) / workload_seconds,
                      "batch_count": len(batches),
                      "legacy_accumulate_calls": model._legacy_accumulate_calls,
                      "peak_rss_bytes": _peak_rss_bytes(),
                      "run_record": record}, sort_keys=True))
    return 0


def _evaluation_worker(args) -> int:
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(args.seed)
    path = args.dataset.expanduser().resolve(strict=True)
    state_path = args.state.expanduser().resolve(strict=True)
    started = time.perf_counter()
    examples = _load_examples(path, args.sample_count, args.batch_size)
    feature_seconds = time.perf_counter() - started
    if not examples:
        raise ValueError("profile evaluation dataset contains no positions")
    saved = torch.load(state_path, map_location="cpu", weights_only=False)
    model = NnueModel(FEATURE_COUNT, args.accumulator_size, args.hidden_size)
    model._legacy_accumulate_calls = 0
    if args.mode == "legacy":
        model._accumulate = MethodType(_legacy_accumulate, model)
    model.load_state_dict(saved["final_parameters"])
    model = model.to(device="cpu", dtype=torch.float32)
    model.eval()
    batches = [examples[index:index + args.batch_size]
               for index in range(0, len(examples), args.batch_size)]
    predictions = []
    started = time.perf_counter()
    with torch.no_grad():
        for batch in batches:
            predictions.append(_predictions(model, batch).detach().cpu())
    evaluation_seconds = time.perf_counter() - started
    config = {"dataset_sha256": _sha256(path), "state_sha256": _sha256(state_path),
              "sample_count": len(examples), "batch_size": args.batch_size,
              "architecture": [args.accumulator_size, args.hidden_size],
              "seed": args.seed, "threads": args.threads,
              "workload": "CPU float32 no_grad evaluation over fixed sampled positions"}
    record = build_run_record(
        tool="training.nnue.profile-evaluation", config=config, seed=args.seed,
        invocation=sys.argv, invocation_source="captured",
        input_paths={"dataset": path, "final_parameters": state_path},
        code_paths=_PROFILE_CODE_PATHS)
    torch.save(torch.cat(predictions), args.output)
    print(json.dumps({"mode": args.mode, "evaluation_sample_count": len(examples),
                      "evaluation_batch_count": len(batches),
                      "evaluation_feature_seconds": feature_seconds,
                      "evaluation_seconds": evaluation_seconds,
                      "evaluation_samples_per_second": len(examples) / evaluation_seconds,
                      "legacy_accumulate_calls": model._legacy_accumulate_calls,
                      "evaluation_peak_rss_bytes": _peak_rss_bytes(),
                      "run_record": record}, sort_keys=True))
    return 0


def _run_worker(command: list[str]) -> dict:
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or result.stdout.strip())
    return json.loads(result.stdout.strip().splitlines()[-1])


def _quantized_parameter_comparison(old_state: dict, new_state: dict) -> dict:
    scale_by_name = {
        "white_bias": PROFILE_TRANSFORMER_SCALE,
        "black_bias": PROFILE_TRANSFORMER_SCALE,
        "white_transformer.weight": PROFILE_TRANSFORMER_SCALE,
        "black_transformer.weight": PROFILE_TRANSFORMER_SCALE,
        "linear1.weight": PROFILE_DENSE_SCALE,
        "linear1.bias": PROFILE_DENSE_SCALE,
        "linear2.weight": PROFILE_DENSE_SCALE,
        "linear2.bias": PROFILE_DENSE_SCALE,
        "output.weight": PROFILE_DENSE_SCALE,
        "output.bias": PROFILE_DENSE_SCALE,
    }
    per_tensor = max(1, MAX_SAMPLE_COUNT // len(scale_by_name))
    primitive_samples = 0
    parameter_count = 0
    maximum_q_difference = 0
    maximum_dequantized_difference = 0.0
    maximum_roundtrip_error = 0.0
    for name, scale in scale_by_name.items():
        old = old_state[name].detach().cpu().reshape(-1)
        new = new_state[name].detach().cpu().reshape(-1)
        if old.shape != new.shape:
            raise RuntimeError(f"profile final parameter shape changed: {name}")
        scale32 = torch.tensor(scale, dtype=torch.float32).item()

        def quantize_tensor(values):
            scaled = values.double() / scale32
            rounded = torch.where(scaled >= 0, torch.floor(scaled + 0.5),
                                  torch.ceil(scaled - 0.5))
            if rounded.numel() and (rounded.min() < -32768 or rounded.max() > 32767):
                raise ValueError(f"profile parameter cannot be represented in v1: {name}")
            return rounded.to(dtype=torch.int32)

        old_q = quantize_tensor(old)
        new_q = quantize_tensor(new)
        difference = (old_q - new_q).abs()
        maximum_q_difference = max(maximum_q_difference, int(difference.max().item()))
        maximum_dequantized_difference = max(
            maximum_dequantized_difference,
            float((difference.double() * scale32).max().item()))
        old_dequantized = old_q.double() * scale32
        new_dequantized = new_q.double() * scale32
        maximum_roundtrip_error = max(
            maximum_roundtrip_error,
            float((old.double() - old_dequantized).abs().max().item()),
            float((new.double() - new_dequantized).abs().max().item()))

        count = min(old.numel(), per_tensor)
        indices = torch.linspace(0, old.numel() - 1, steps=count).round().long()
        for old_value, new_value, old_encoded, new_encoded in zip(
                old.index_select(0, indices).tolist(),
                new.index_select(0, indices).tolist(),
                old_q.index_select(0, indices).tolist(),
                new_q.index_select(0, indices).tolist()):
            if quantize(old_value, scale) != old_encoded or quantize(new_value, scale) != new_encoded:
                raise RuntimeError("profile quantization disagrees with NNUE v1 exporter")
            primitive_samples += 1
        parameter_count += old.numel()
    return {
        "parameter_count": parameter_count,
        "quantize_primitive_sample_count": primitive_samples,
        "scales": {"transformer": PROFILE_TRANSFORMER_SCALE,
                   "dense": PROFILE_DENSE_SCALE},
        "max_abs_int16_difference": maximum_q_difference,
        "max_abs_dequantized_difference": maximum_dequantized_difference,
        "max_abs_float_to_export_roundtrip_error": maximum_roundtrip_error,
        "within_tolerance": maximum_q_difference <= EXPORTED_PARAMETER_LSB_TOLERANCE,
    }


def profile_dataset(dataset: Path, *, sample_count: int = 2048,
                    batch_size: int = 256, accumulator_size: int = 64,
                    hidden_size: int = 16, learning_rate: float = 0.001,
                    seed: int = 0, threads: int = 2,
                    tolerance: float = 1e-6) -> dict:
    """Run identical old/new workloads in separate processes and compare evidence."""
    dataset = Path(dataset).expanduser().resolve(strict=True)
    if not 1 <= sample_count <= MAX_SAMPLE_COUNT:
        raise ValueError(f"sample_count must be in [1, {MAX_SAMPLE_COUNT}]")
    if batch_size < 1 or threads < 1:
        raise ValueError("batch_size and threads must be positive")
    if (accumulator_size, hidden_size) not in SUPPORTED_ARCHITECTURES:
        raise ValueError(f"profile dimensions must be one of {describe_architectures()}")
    if (not learning_rate > 0 or not tolerance >= 0
            or not math.isfinite(learning_rate) or not math.isfinite(tolerance)):
        raise ValueError("learning_rate must be positive and tolerance nonnegative")
    summaries = {}
    with tempfile.TemporaryDirectory(prefix="nnue-profile-") as directory:
        root = Path(directory)
        output_paths = {}
        for mode in ("legacy", "embedding_bag"):
            output = root / f"{mode}.pt"
            output_paths[mode] = output
            command = [sys.executable, "-m", "training.nnue.profile", "--worker",
                       "--mode", mode, str(dataset),
                       "--output", str(output), "--sample-count", str(sample_count),
                       "--batch-size", str(batch_size), "--accumulator-size",
                       str(accumulator_size), "--hidden-size", str(hidden_size),
                       "--learning-rate", str(learning_rate), "--seed", str(seed),
                       "--threads", str(threads)]
            summaries[mode] = _run_worker(command)
            summaries[mode]["evidence"] = torch.load(output, map_location="cpu",
                                                       weights_only=False)

        for mode in ("legacy", "embedding_bag"):
            evaluation_output = root / f"{mode}.evaluation.pt"
            command = [sys.executable, "-m", "training.nnue.profile", "--eval-worker",
                       "--mode", mode, str(dataset), "--state", str(output_paths[mode]),
                       "--output", str(evaluation_output), "--sample-count", str(sample_count),
                       "--batch-size", str(batch_size), "--accumulator-size",
                       str(accumulator_size), "--hidden-size", str(hidden_size),
                       "--seed", str(seed), "--threads", str(threads)]
            summaries[mode]["evaluation"] = _run_worker(command)
            summaries[mode]["evaluation"]["predictions"] = torch.load(
                evaluation_output, map_location="cpu", weights_only=False)

    old, new = summaries["legacy"], summaries["embedding_bag"]
    if old["sample_count"] != new["sample_count"]:
        raise RuntimeError("profile workers processed different sample counts")
    comparisons = {}
    for name in ("predictions", "gradients", "parameters"):
        old_values, new_values = old["evidence"][name], new["evidence"][name]
        if isinstance(old_values, dict):
            differences = [float((old_values[key] - new_values[key]).abs().max().item())
                           for key in old_values]
            maximum = max(differences, default=0.0)
        else:
            maximum = float((old_values - new_values).abs().max().item())
        comparisons[name] = {"max_abs_difference": maximum,
                             "within_tolerance": maximum <= tolerance}
    comparisons["first_step_parameters"] = comparisons["parameters"]
    old_final = old["evidence"]["final_parameters"]
    new_final = new["evidence"]["final_parameters"]
    final_differences = [float((old_final[key] - new_final[key]).abs().max().item())
                         for key in old_final]
    final_maximum = max(final_differences, default=0.0)
    comparisons["final_parameters"] = {
        "max_abs_difference": final_maximum,
        "within_tolerance": final_maximum <= FINAL_PARAMETER_TOLERANCE,
    }
    old_eval = old["evaluation"]["predictions"]
    new_eval = new["evaluation"]["predictions"]
    eval_maximum = float((old_eval - new_eval).abs().max().item())
    comparisons["evaluation_predictions"] = {
        "max_abs_difference": eval_maximum,
        "within_tolerance": eval_maximum <= EVALUATION_PREDICTION_TOLERANCE,
    }
    old["evaluation"].pop("predictions")
    new["evaluation"].pop("predictions")
    for result in (old, new):
        for name in ("predictions", "gradients", "parameters"):
            result["evidence"].pop(name)
    comparisons["exported_parameters"] = _quantized_parameter_comparison(
        old_final, new_final)
    limits = {
        "predictions": tolerance,
        "gradients": tolerance,
        "first_step_parameters": tolerance,
        "final_parameters": FINAL_PARAMETER_TOLERANCE,
        "evaluation_predictions": EVALUATION_PREDICTION_TOLERANCE,
        "exported_parameter_int16_lsb": EXPORTED_PARAMETER_LSB_TOLERANCE,
        "exported_parameter_float_roundtrip": max(
            PROFILE_TRANSFORMER_SCALE, PROFILE_DENSE_SCALE) / 2.0 + 1e-7,
    }
    comparisons["exported_parameters"]["roundtrip_within_tolerance"] = (
        comparisons["exported_parameters"]["max_abs_float_to_export_roundtrip_error"]
        <= limits["exported_parameter_float_roundtrip"])
    failed = [name for name, result in comparisons.items()
              if not result.get("within_tolerance", True)
              or (name == "exported_parameters"
                  and not result["roundtrip_within_tolerance"])]
    if failed:
        raise RuntimeError(
            f"profile fidelity exceeded declared limits {limits}; "
            f"failed={failed}; comparisons={comparisons}")
    for result in summaries.values():
        del result["evidence"]
    return {"profile_version": 3, "dataset": {"path": str(dataset),
                                                "sha256": _sha256(dataset)},
            "configuration": {"sample_count": old["sample_count"],
                              "evaluation_sample_count": old["evaluation"]["evaluation_sample_count"],
                              "batch_size": batch_size,
                              "architecture": [accumulator_size, hidden_size],
                              "learning_rate": learning_rate, "seed": seed,
                              "threads": threads, "tolerance": tolerance,
                              "quantization_scales": {
                                  "transformer": PROFILE_TRANSFORMER_SCALE,
                                  "dense": PROFILE_DENSE_SCALE,
                                  "output": PROFILE_OUTPUT_SCALE}},
            "numeric_limits": limits,
            "legacy": old, "embedding_bag": new, "comparison": comparisons,
            "speedup": old["workload_seconds"] / new["workload_seconds"]}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, nargs="?")
    parser.add_argument("--sample-count", type=int, default=2048)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--accumulator-size", type=int, choices=(64, 256, 512), default=64)
    parser.add_argument("--hidden-size", type=int, choices=(16, 32), default=16)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--tolerance", type=float, default=1e-6)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--eval-worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--mode", choices=("legacy", "embedding_bag"),
                        help=argparse.SUPPRESS)
    parser.add_argument("--output", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--state", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    try:
        if args.worker:
            if args.dataset is None or args.output is None or args.mode is None:
                raise ValueError("profile worker arguments are incomplete")
            return _worker(args)
        if args.eval_worker:
            if (args.dataset is None or args.output is None or args.state is None
                    or args.mode is None):
                raise ValueError("profile evaluation worker arguments are incomplete")
            return _evaluation_worker(args)
        if args.dataset is None:
            parser.error("dataset is required")
        print(json.dumps(profile_dataset(
            args.dataset, sample_count=args.sample_count, batch_size=args.batch_size,
            accumulator_size=args.accumulator_size, hidden_size=args.hidden_size,
            learning_rate=args.learning_rate, seed=args.seed, threads=args.threads,
            tolerance=args.tolerance), indent=2, sort_keys=True))
        return 0
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        print(f"NNUE profile failed: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
