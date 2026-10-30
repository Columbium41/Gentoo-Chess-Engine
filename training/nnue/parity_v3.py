"""Parity of a v3 network between the C++ runtime and ``v3_reference``.

``run_v3_parity(helper, network)`` writes a few thousand FENs, runs the C++
helper ``nnue_v3_eval NETWORK FENS_FILE`` (one ``out<TAB>runtime`` line per
FEN, ``docs/nnue-v3-format.md`` section 6), and requires every ``out`` to
equal the Python integer reference exactly; ``runtime`` must agree to
float32 printing precision. The positions are the predefined parity set
(``parity-positions-v1.json``) plus seeded random games that prefer king
moves, so king-bucket changes and horizontal-mirror crossings (an own king
moving between the d- and e-files) are covered for both colors. Coverage
counts are part of the report and are required.

``float_integer_agreement(checkpoint, network, boards, side_to_move)``
compares the float model of a ``halfka_v3`` checkpoint with the quantized
file's integer evaluation, in runtime units. For a quantization-aware
checkpoint (``"quantization_aware": true`` in its config) the model runs its
exact integer forward, so the difference must be about zero; the report's
``forward`` field says which forward was compared.

Gate-grade report: with ``--manifest`` (plus ``--checkpoint``,
``--dataset`` and a helper; optionally ``--engine``), ``build_gate_report``
writes a versioned report (``kind`` ``nnue-v3-candidate-parity``) with a
canonical ``report_sha256``, the candidate's network/checkpoint/manifest
identities (checked against the manifest), the v3 header facts, the parity
result and coverage, the float-vs-integer block, the identities of the
packed dataset, the helper binary and its build (``nnue_v3_eval
--build-info``), the engine's activation of the network (``--engine``), and
the v3 Python code. ``verify_v3_parity_report`` checks such a report for the
strength gate; ``training.strength_gate`` uses it for v3 candidates.

Command line (``--helper`` defaults to ``$NNUE_V3_EVAL``)::

    python -m training.nnue.parity_v3 NETWORK [--helper PATH] [--positions N]
        [--checkpoint CKPT --dataset PACKED_DIR --rows N] [--report PATH]
        [--manifest MANIFEST [--engine ENGINE]]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from .format_v3 import V3_VERSION, file_version, read_v3
from .network_manifest import verify_network_manifest
from .parity import (OPTIMIZED_BUILD_TYPES, _canonical_hash, _current_runtime_sources,
                     _identity, _parse_runtime_sources, _sha256, parse_helper_tsv)
from .v3_reference import V3Reference

DEFAULT_POSITIONS = 3000
MAX_SUBPROCESS_SECONDS = 300
RUNTIME_TOLERANCE = 1e-6
POSITION_SET = Path(__file__).with_name("parity-positions-v1.json")
REQUIRED_COVERAGE = ("white_to_move", "black_to_move", "white_king_moves",
                     "black_king_moves", "white_mirror_crossings",
                     "black_mirror_crossings")
MIN_COVERAGE = 20

# Gate-grade report (build_gate_report / verify_v3_parity_report).
V3_PARITY_REPORT_VERSION = 1
V3_PARITY_REPORT_KIND = "nnue-v3-candidate-parity"
HELPER_NAME = "nnue_v3_eval"
HELPER_SOURCE = "src/nnue_v3_eval.cpp"
# A quantization-aware checkpoint's forward is the integer network computed in
# float32; the measured residual is float rounding (about 1e-5). One step of
# the integer output is output_scale / 8128 (0.0123 runtime units at scale
# 100), so 1e-3 is far above rounding and far below any real disagreement.
QAT_MAX_DIFFERENCE = 1e-3
# A plain float checkpoint is quantized after training. Its mean drift may not
# exceed 2 runtime units, the per-position integer tolerance that v1/v2
# parity allows (parity.INTEGER_TOLERANCE); the mean is used because v3's
# 8-bit dense layers make single-position drift heavier-tailed.
FLOAT_MEAN_DIFFERENCE = 2.0
MIN_GATE_POSITIONS = DEFAULT_POSITIONS
MIN_GATE_ROWS = 10_000
V3_CODE_PATHS = ("training/nnue/parity_v3.py", "training/nnue/v3_reference.py",
                 "training/nnue/format_v3.py", "training/nnue/features_v3.py",
                 "training/nnue/model_v3.py")
REPO_ROOT = Path(__file__).resolve().parents[2]


def _predefined_fens() -> list[str]:
    document = json.loads(POSITION_SET.read_text(encoding="utf-8"))
    fens = []
    for case in document["cases"]:
        fens.extend(case[key] for key in ("before_fen", "fen") if key in case)
    return fens


def parity_positions(count: int = DEFAULT_POSITIONS, seed: int = 0):
    """Return ``(fens, coverage)``: predefined positions, then seeded random games.

    In the games a king move is chosen with probability 0.4 when one is
    legal, so kings walk across the board and through the d/e mirror line.
    Every position along a game is kept, in order, so consecutive FENs are
    single-move transitions.
    """
    import chess
    fens = list(dict.fromkeys(_predefined_fens()))
    rng = random.Random(seed)
    coverage = dict.fromkeys(REQUIRED_COVERAGE, 0)
    while len(fens) < count:
        board = chess.Board()
        fens.append(board.fen())
        for _ in range(rng.randrange(40, 160)):
            moves = list(board.legal_moves)
            if not moves or len(fens) >= count:
                break
            kings = [move for move in moves
                     if board.piece_type_at(move.from_square) == chess.KING]
            move = rng.choice(kings if kings and rng.random() < 0.4 else moves)
            color = "white" if board.turn else "black"
            if board.piece_type_at(move.from_square) == chess.KING:
                coverage[f"{color}_king_moves"] += 1
                if (chess.square_file(move.from_square) >= 4) != (
                        chess.square_file(move.to_square) >= 4):
                    coverage[f"{color}_mirror_crossings"] += 1
            board.push(move)
            fens.append(board.fen())
            if board.is_game_over(claim_draw=False):
                break
    fens = fens[:count]
    for fen in fens:
        coverage["white_to_move" if fen.split()[1] == "w" else "black_to_move"] += 1
    return fens, coverage


def parse_helper_output(text: str, expected_lines: int) -> tuple[np.ndarray, np.ndarray]:
    """Parse ``out<TAB>runtime`` lines into int64 and float64 arrays."""
    lines = [line for line in text.splitlines() if line.strip()]
    if len(lines) != expected_lines:
        raise ValueError(f"helper printed {len(lines)} lines for {expected_lines} FENs")
    out, runtime = [], []
    for number, line in enumerate(lines, 1):
        fields = line.split("\t")
        if len(fields) != 2:
            raise ValueError(f"helper line {number} is not out<TAB>runtime: {line!r}")
        try:
            out.append(int(fields[0]))
            value = float(fields[1])
        except ValueError as error:
            raise ValueError(f"helper line {number} is not numeric: {line!r}") from error
        if not math.isfinite(value):
            raise ValueError(f"helper line {number} has a non-finite runtime")
        runtime.append(value)
    return np.array(out, dtype=np.int64), np.array(runtime, dtype=np.float64)


def run_helper(helper: Path, network: Path, fens) -> tuple[np.ndarray, np.ndarray]:
    with tempfile.TemporaryDirectory() as directory:
        fens_path = Path(directory) / "positions.fen"
        fens_path.write_text("\n".join(fens) + "\n", encoding="utf-8")
        completed = subprocess.run([str(helper), str(network), str(fens_path)],
                                   capture_output=True, text=True,
                                   timeout=MAX_SUBPROCESS_SECONDS, check=False)
    if completed.returncode != 0:
        raise ValueError(f"helper exited with {completed.returncode}: "
                         f"{completed.stderr.strip()[:500]}")
    return parse_helper_output(completed.stdout, len(fens))


def run_v3_parity(helper: Path, network: Path, *, positions: int = DEFAULT_POSITIONS,
                  seed: int = 0, fens=None) -> dict:
    """Compare the helper with ``v3_reference`` and return a report (``status``)."""
    coverage = None
    if fens is None:
        fens, coverage = parity_positions(positions, seed)
    fens = list(fens)
    reference = V3Reference(network)
    expected_out, expected_runtime = reference.evaluate_fens(fens)
    actual_out, actual_runtime = run_helper(Path(helper), Path(network), fens)
    differing = np.flatnonzero(expected_out != actual_out)
    # %.9g round-trips float32, so the parsed value is compared as float32.
    runtime_error = np.abs(actual_runtime.astype(np.float32).astype(np.float64)
                           - expected_runtime.astype(np.float64))
    runtime_bad = np.flatnonzero(
        runtime_error > RUNTIME_TOLERANCE * np.maximum(1.0, np.abs(expected_runtime)))
    missing = ([name for name in REQUIRED_COVERAGE if coverage[name] < MIN_COVERAGE]
               if coverage is not None else [])
    status = "passed" if not len(differing) and not len(runtime_bad) and not missing else "failed"
    return {
        "status": status,
        "network": str(Path(network).resolve()),
        "helper": str(Path(helper).resolve()),
        "accumulator_size": reference.width,
        "output_buckets": reference.buckets,
        "positions": len(fens),
        "out_mismatches": int(len(differing)),
        "runtime_mismatches": int(len(runtime_bad)),
        "max_runtime_difference": float(runtime_error.max(initial=0.0)),
        "first_mismatches": [{"fen": fens[index], "expected_out": int(expected_out[index]),
                              "actual_out": int(actual_out[index])}
                             for index in differing[:10]],
        "coverage": coverage,
        "missing_coverage": missing,
    }


def load_checkpoint_model(checkpoint: Path):
    """The model of a ``halfka_v3`` checkpoint (factorizer kept unfolded).

    ``model_from_config`` puts a quantization-aware checkpoint's model in
    quantization-aware mode.
    """
    import torch
    from .model import model_from_config
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = model_from_config(saved["config"])
    model.load_state_dict(saved["model_state_dict"])
    return model.eval()


def float_integer_agreement(checkpoint: Path, network: Path, boards, side_to_move,
                            batch_size: int = 8192) -> dict:
    """Max/mean |float model - integer file| in runtime units over the boards."""
    import torch
    from .features_v3 import halfka_bags
    model = load_checkpoint_model(Path(checkpoint))
    header, _ = read_v3(network)
    reference = V3Reference(network)
    boards = np.asarray(boards, dtype=np.uint8)
    side_to_move = np.asarray(side_to_move, dtype=bool)
    floats = []
    with torch.no_grad():
        for start in range(0, len(boards), batch_size):
            chunk = boards[start:start + batch_size]
            white, black, offsets = halfka_bags(chunk)
            floats.append(model.forward_bags(
                torch.from_numpy(white), torch.from_numpy(black), torch.from_numpy(offsets),
                torch.from_numpy(side_to_move[start:start + batch_size])).flatten().numpy())
    expected = np.concatenate(floats).astype(np.float64) * header.output_scale
    _, runtime = reference.evaluate(boards, side_to_move)
    error = np.abs(runtime.astype(np.float64) - expected)
    return {"rows": int(len(boards)), "max_abs_difference": float(error.max(initial=0.0)),
            "mean_abs_difference": float(error.mean()) if len(error) else 0.0,
            "p99_abs_difference": float(np.percentile(error, 99)) if len(error) else 0.0,
            "float_runtime_mean_abs": float(np.abs(expected).mean()) if len(error) else 0.0,
            "forward": "quantized" if getattr(model, "quantization_aware", False) else "float",
            "units": "runtime"}


def dataset_sample(dataset: Path, rows: int, seed: int = 0):
    """Seeded validation rows ``(boards, side_to_move)`` of a packed dataset."""
    from .packed import PackedDataset
    data = PackedDataset(dataset, verify_hashes=False)
    index = np.random.default_rng(seed).choice(
        data.validation_index, size=min(rows, len(data.validation_index)), replace=False)
    columns = data.rows(index)
    return columns["board"], columns["side_to_move"].astype(bool)


def _code_closure() -> dict[str, str]:
    return {relative: _sha256(REPO_ROOT / relative) for relative in V3_CODE_PATHS}


def checkpoint_quantization_aware(checkpoint: Path) -> bool:
    import torch
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    config = saved.get("config") if isinstance(saved, dict) else None
    if not isinstance(config, dict) or config.get("architecture") != "halfka_v3":
        raise ValueError(f"{checkpoint} is not a halfka_v3 checkpoint")
    return bool(config.get("quantization_aware"))


def helper_build_info(helper: Path) -> dict:
    """The helper's ``--build-info`` identity (parity-helper TSV metadata rows)."""
    completed = subprocess.run([str(helper), "--build-info"], capture_output=True, text=True,
                               timeout=60, check=False)
    if completed.returncode != 0:
        raise ValueError(f"{helper} --build-info exited with {completed.returncode}: "
                         f"{completed.stderr.strip()[:500]}")
    records = parse_helper_tsv(completed.stdout)
    values = {}
    for key in ("helper", "build_type", "build_identity", "compiler"):
        record = records.get(("metadata", key))
        if record is None or record["status"] != "pass":
            raise ValueError(f"{helper} --build-info lacks metadata {key}")
        values[key] = record["value"]
    if values["helper"] != HELPER_NAME:
        raise ValueError(f"helper reports identity {values['helper']!r}, expected {HELPER_NAME}")
    identity = values["build_identity"]
    if len(identity) != 64 or any(character not in "0123456789abcdef" for character in identity):
        raise ValueError(f"{helper} build identity is malformed")
    sources = records.get(("metadata", "runtime_sources"))
    runtime = _parse_runtime_sources(sources["value"]) if sources is not None else None
    return {**values,
            "runtime_sources_sha256": None if runtime is None else _canonical_hash(runtime),
            "runtime_sources_current": runtime is not None and runtime == _current_runtime_sources()}


def engine_activation(engine: Path, network: Path) -> dict:
    """Load ``network`` in the UCI engine and return its activation record."""
    from chess import engine as chess_engine
    from training.uci_activation import verify_engine_activation
    try:
        process = chess_engine.SimpleEngine.popen_uci(str(engine), timeout=10.0)
        try:
            process.configure({"NNUEFile": str(network)})
            return verify_engine_activation(process, network, timeout=10.0)
        finally:
            process.quit()
    except Exception as error:  # recorded, and the report fails
        return {"status": "failed", "failure": f"{type(error).__name__}: {error}"}


def build_gate_report(network: Path, manifest: Path, checkpoint: Path, dataset: Path,
                      helper: Path, *, engine: Path | None = None,
                      positions: int = DEFAULT_POSITIONS, seed: int = 0, rows: int = 100_000,
                      invocation=None) -> dict:
    """Run parity and float-vs-integer agreement and return a gate-grade report."""
    network, manifest, checkpoint = (Path(path).resolve() for path in (network, manifest,
                                                                      checkpoint))
    dataset, helper = Path(dataset).resolve(), Path(helper).resolve()
    declared = verify_network_manifest(network, manifest)
    failures = []
    candidate = {"network": _identity(network), "checkpoint": _identity(checkpoint),
                 "manifest": _identity(manifest)}
    declared_checkpoint = declared.get("checkpoint") or {}
    if (declared_checkpoint.get("sha256") != candidate["checkpoint"]["sha256"] or
            Path(declared_checkpoint.get("path", "")).resolve() != checkpoint):
        failures.append("checkpoint does not match the candidate manifest")
    header, _ = read_v3(network)
    candidate["header"] = {"version": header.version, "accumulator_size": header.accumulator_size,
                           "output_buckets": header.output_buckets,
                           "output_scale": header.output_scale}
    architecture = declared.get("architecture") or {}
    if (architecture.get("accumulator_size"), architecture.get("output_buckets")) != (
            header.accumulator_size, header.output_buckets):
        failures.append("manifest architecture does not match the v3 header")
    candidate["quantization_aware"] = checkpoint_quantization_aware(checkpoint)

    from .packed import MANIFEST_NAME
    dataset_manifest = _identity(dataset / MANIFEST_NAME)
    declared_dataset = declared.get("dataset_manifest") or {}
    if dataset_manifest["sha256"] != declared_dataset.get("sha256"):
        failures.append("dataset is not the candidate's training dataset")

    parity = run_v3_parity(helper, network, positions=positions, seed=seed)
    boards, side = dataset_sample(dataset, rows, seed)
    agreement = float_integer_agreement(checkpoint, network, boards, side)
    build = helper_build_info(helper)
    report = {
        "kind": V3_PARITY_REPORT_KIND,
        "v3_parity_report_version": V3_PARITY_REPORT_VERSION,
        "candidate": candidate,
        "config": {"positions": positions, "seed": seed, "rows": rows},
        "invocation": list(invocation) if invocation is not None else None,
        "tolerances": {"qat_max_abs_runtime_units": QAT_MAX_DIFFERENCE,
                       "float_mean_abs_runtime_units": FLOAT_MEAN_DIFFERENCE,
                       "runtime_relative": RUNTIME_TOLERANCE},
        "parity": parity,
        "float_vs_integer": agreement,
        "dataset": {"path": str(dataset), "manifest": dataset_manifest},
        "helper": {**_identity(helper), "build": build,
                   "source": _identity(REPO_ROOT / HELPER_SOURCE)},
        "code": _code_closure(),
    }
    if engine is not None:
        engine = Path(engine).resolve()
        report["engine"] = {**_identity(engine), "activation": engine_activation(engine, network)}
    else:
        report["engine"] = None

    if parity["status"] != "passed":
        failures.append("helper output differs from the v3 reference")
    expected_forward = "quantized" if candidate["quantization_aware"] else "float"
    if agreement["forward"] != expected_forward:
        failures.append("float-vs-integer forward does not match the checkpoint")
    elif candidate["quantization_aware"] and agreement["max_abs_difference"] > QAT_MAX_DIFFERENCE:
        failures.append("quantized forward differs from the integer file")
    elif (not candidate["quantization_aware"] and
          agreement["mean_abs_difference"] > FLOAT_MEAN_DIFFERENCE):
        failures.append("float checkpoint drifts from the integer file beyond the ceiling")
    if not build["runtime_sources_current"]:
        failures.append("helper was built from stale or unreported C++ runtime sources")
    if report["engine"] is not None:
        activation = report["engine"]["activation"]
        if activation.get("status") != "confirmed":
            failures.append("engine did not confirm the candidate network")
        elif (activation.get("build_type"), activation.get("build_identity")) != (
                build["build_type"], build["build_identity"]):
            failures.append("engine and helper report different builds")
    report["required_coverage_satisfied"] = (
        parity["coverage"] is not None and not parity["missing_coverage"] and
        parity["positions"] >= MIN_GATE_POSITIONS and agreement["rows"] >= MIN_GATE_ROWS)
    report["failures"] = failures
    report["status"] = "passed" if not failures else "failed"
    report["report_sha256"] = _canonical_hash(report)
    return report


def _require_identity(identity, path: Path | None, label: str) -> None:
    if (not isinstance(identity, dict) or not isinstance(identity.get("path"), str) or
            not isinstance(identity.get("sha256"), str)):
        raise ValueError(f"v3 parity report {label} identity is missing")
    if path is not None and identity["path"] != str(Path(path).resolve()):
        raise ValueError(f"v3 parity report {label} path does not match")
    current = Path(identity["path"])
    if not current.is_file() or _sha256(current) != identity["sha256"]:
        raise ValueError(f"v3 parity report {label} identity is stale")


def _finite_number(value, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"v3 parity report {label} is missing or not finite")
    return float(value)


def verify_v3_parity_report(report_path: Path, candidate_manifest: Path, *,
                            helper_binary: Path | None = None,
                            engine_binary: Path | None = None,
                            require_optimized: bool = True) -> dict:
    """Reject stale, failed, tampered, or incomplete v3 parity evidence for the gate.

    The engine is matched by content (sha256), so a byte-identical copy of the
    tested engine verifies; its build identity must equal the helper's.
    Campaign evidence requires a tested engine and an optimized build; pass
    ``require_optimized=False`` only for diagnostic evidence.
    """
    report_path, candidate_manifest = Path(report_path).resolve(), Path(candidate_manifest).resolve()
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError(f"v3 parity report is missing or invalid: {report_path}") from error
    if (not isinstance(report, dict) or report.get("kind") != V3_PARITY_REPORT_KIND or
            report.get("v3_parity_report_version") != V3_PARITY_REPORT_VERSION):
        raise ValueError("unsupported v3 parity report schema")
    unhashed = dict(report)
    reported_hash = unhashed.pop("report_sha256", None)
    if not isinstance(reported_hash, str) or reported_hash != _canonical_hash(unhashed):
        raise ValueError("v3 parity report digest does not match its contents")
    if report.get("status") != "passed" or report.get("failures") != []:
        raise ValueError("v3 candidate parity report failed")
    if report.get("required_coverage_satisfied") is not True:
        raise ValueError("v3 candidate parity required coverage is incomplete")

    # Candidate identities, consistent with the manifest and the files.
    manifest_value = json.loads(candidate_manifest.read_text(encoding="utf-8"))
    network = Path(manifest_value["network"]["path"]).resolve()
    manifest = verify_network_manifest(network, candidate_manifest)
    checkpoint = Path(manifest["checkpoint"]["path"]).resolve()
    candidate = report.get("candidate")
    if not isinstance(candidate, dict):
        raise ValueError("v3 parity report candidate is missing")
    for key, path in (("network", network), ("checkpoint", checkpoint),
                      ("manifest", candidate_manifest)):
        _require_identity(candidate.get(key), path, f"candidate {key}")
    if manifest["checkpoint"].get("sha256") != candidate["checkpoint"]["sha256"]:
        raise ValueError("network manifest checkpoint checksum does not match v3 parity report")

    # A v3 network whose header facts match the report and the manifest.
    if file_version(network) != V3_VERSION or manifest.get("format", {}).get("version") != V3_VERSION:
        raise ValueError("v3 parity evidence requires a version 3 network")
    header, _ = read_v3(network)
    facts = {"version": header.version, "accumulator_size": header.accumulator_size,
             "output_buckets": header.output_buckets, "output_scale": header.output_scale}
    if candidate.get("header") != facts:
        raise ValueError("v3 parity report header facts do not match the network")
    architecture = manifest.get("architecture", {})
    if (architecture.get("accumulator_size"), architecture.get("output_buckets")) != (
            header.accumulator_size, header.output_buckets):
        raise ValueError("candidate manifest architecture does not match the v3 header")

    if report.get("tolerances") != {"qat_max_abs_runtime_units": QAT_MAX_DIFFERENCE,
                                    "float_mean_abs_runtime_units": FLOAT_MEAN_DIFFERENCE,
                                    "runtime_relative": RUNTIME_TOLERANCE}:
        raise ValueError("v3 parity report tolerances differ from the required limits")

    # Exact parity with coverage.
    parity = report.get("parity")
    if not isinstance(parity, dict) or parity.get("status") != "passed":
        raise ValueError("v3 parity comparison failed")
    if (parity.get("out_mismatches") != 0 or parity.get("runtime_mismatches") != 0 or
            parity.get("first_mismatches") != []):
        raise ValueError("v3 parity report has helper/reference mismatches")
    if parity.get("network") != str(network):
        raise ValueError("v3 parity was run on a different network path")
    count = parity.get("positions")
    if not isinstance(count, int) or isinstance(count, bool) or count < MIN_GATE_POSITIONS:
        raise ValueError("v3 parity covers too few positions")
    coverage = parity.get("coverage")
    if (not isinstance(coverage, dict) or parity.get("missing_coverage") != [] or
            any(not isinstance(coverage.get(name), int) or coverage[name] < MIN_COVERAGE
                for name in REQUIRED_COVERAGE)):
        raise ValueError("v3 parity report required coverage is missing")
    if (parity.get("accumulator_size"), parity.get("output_buckets")) != (
            header.accumulator_size, header.output_buckets):
        raise ValueError("v3 parity dimensions do not match the network")

    # The checkpoint and the integer file agree.
    agreement = report.get("float_vs_integer")
    if not isinstance(agreement, dict) or agreement.get("units") != "runtime":
        raise ValueError("v3 parity report float-vs-integer block is missing")
    rows = agreement.get("rows")
    if not isinstance(rows, int) or isinstance(rows, bool) or rows < MIN_GATE_ROWS:
        raise ValueError("v3 float-vs-integer comparison covers too few rows")
    maximum = _finite_number(agreement.get("max_abs_difference"), "max difference")
    mean = _finite_number(agreement.get("mean_abs_difference"), "mean difference")
    quantization_aware = checkpoint_quantization_aware(checkpoint)
    if candidate.get("quantization_aware") is not quantization_aware:
        raise ValueError("v3 parity report misstates the checkpoint's quantization-aware mode")
    if agreement.get("forward") != ("quantized" if quantization_aware else "float"):
        raise ValueError("v3 float-vs-integer block used the wrong forward for the checkpoint")
    if quantization_aware and maximum > QAT_MAX_DIFFERENCE:
        raise ValueError(f"quantized forward differs from the network by {maximum:g} "
                         f"runtime units (limit {QAT_MAX_DIFFERENCE:g})")
    if not quantization_aware and mean > FLOAT_MEAN_DIFFERENCE:
        raise ValueError(f"float checkpoint drifts from the network by {mean:g} runtime "
                         f"units on average (limit {FLOAT_MEAN_DIFFERENCE:g})")
    dataset = report.get("dataset")
    if not isinstance(dataset, dict):
        raise ValueError("v3 parity report dataset identity is missing")
    _require_identity(dataset.get("manifest"), None, "dataset manifest")
    if dataset["manifest"]["sha256"] != (manifest.get("dataset_manifest") or {}).get("sha256"):
        raise ValueError("v3 float-vs-integer rows are not from the candidate's dataset")

    # Helper binary and build.
    helper = report.get("helper")
    if not isinstance(helper, dict):
        raise ValueError("v3 parity report helper identity is missing")
    _require_identity(helper, None, "helper")
    if helper_binary is not None and helper["sha256"] != _sha256(Path(helper_binary)):
        raise ValueError("v3 parity report helper binary does not match --v3-helper")
    if parity.get("helper") != helper["path"]:
        raise ValueError("v3 parity was run with a different helper")
    _require_identity(helper.get("source"), REPO_ROOT / HELPER_SOURCE, "helper source")
    build = helper.get("build")
    if (not isinstance(build, dict) or build.get("helper") != HELPER_NAME or
            not isinstance(build.get("build_type"), str) or
            not isinstance(build.get("build_identity"), str) or
            len(build["build_identity"]) != 64):
        raise ValueError("v3 parity report helper build identity is missing")
    if build.get("runtime_sources_sha256") != _canonical_hash(_current_runtime_sources()):
        raise ValueError("v3 parity helper was built from stale C++ runtime sources")
    if require_optimized and build["build_type"].lower() not in OPTIMIZED_BUILD_TYPES:
        raise ValueError(f"campaign v3 parity requires an optimized build, not {build['build_type']}")

    # Engine: tested with this network, same build as the helper.
    engine = report.get("engine")
    if engine_binary is not None or require_optimized or engine is not None:
        if not isinstance(engine, dict):
            raise ValueError("v3 parity report has no tested engine")
        _require_identity(engine, None, "engine")
        if engine_binary is not None and engine["sha256"] != _sha256(Path(engine_binary)):
            raise ValueError("gate engine is not the engine the v3 parity report tested")
        activation = engine.get("activation")
        if (not isinstance(activation, dict) or activation.get("status") != "confirmed" or
                activation.get("evaluator") != "nnue" or
                activation.get("network_sha256") != candidate["network"]["sha256"]):
            raise ValueError("v3 parity report engine did not confirm the candidate network")
        if (activation.get("build_type"), activation.get("build_identity")) != (
                build["build_type"], build["build_identity"]):
            raise ValueError("v3 parity helper and engine report different builds")

    if report.get("code") != _code_closure():
        raise ValueError("v3 parity Python code is stale")
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("network", type=Path)
    parser.add_argument("--helper", type=Path, default=os.environ.get("NNUE_V3_EVAL"),
                        help="nnue_v3_eval binary (default: $NNUE_V3_EVAL)")
    parser.add_argument("--positions", type=int, default=DEFAULT_POSITIONS)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--checkpoint", type=Path,
                        help="also compare this halfka_v3 checkpoint's float model")
    parser.add_argument("--dataset", type=Path, help="packed dataset for --checkpoint rows")
    parser.add_argument("--rows", type=int, default=100_000)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--manifest", type=Path,
                        help="candidate manifest: write a gate-grade report (needs --helper, "
                             "--checkpoint and --dataset)")
    parser.add_argument("--engine", type=Path,
                        help="with --manifest: UCI engine that must load the network; its "
                             "build must match the helper's")
    args = parser.parse_args(argv)
    if args.manifest is not None:
        if args.helper is None or args.checkpoint is None or args.dataset is None:
            parser.error("--manifest needs --helper (or NNUE_V3_EVAL), --checkpoint and --dataset")
        try:
            report = build_gate_report(
                args.network, args.manifest, args.checkpoint, args.dataset, args.helper,
                engine=args.engine, positions=args.positions, seed=args.seed, rows=args.rows,
                invocation=sys.argv if argv is None else ["parity_v3", *argv])
        except (OSError, ValueError, subprocess.TimeoutExpired) as error:
            print(f"v3 parity failed: {error}", file=sys.stderr)
            return 2
        text = json.dumps(report, indent=2, sort_keys=True, allow_nan=False)
        if args.report is not None:
            args.report.write_text(text + "\n", encoding="utf-8")
        print(json.dumps({"status": report["status"], "failures": report["failures"],
                          "required_coverage_satisfied": report["required_coverage_satisfied"],
                          "report": str(args.report.resolve()) if args.report else None},
                         sort_keys=True))
        return 0 if report["status"] == "passed" and report["required_coverage_satisfied"] else 1
    if args.engine is not None:
        parser.error("--engine needs --manifest")
    report: dict = {}
    try:
        if args.helper is not None:
            report["parity"] = run_v3_parity(args.helper, args.network,
                                             positions=args.positions, seed=args.seed)
        if args.checkpoint is not None:
            if args.dataset is None:
                parser.error("--checkpoint needs --dataset")
            boards, side = dataset_sample(args.dataset, args.rows, args.seed)
            report["float_vs_integer"] = float_integer_agreement(args.checkpoint, args.network,
                                                                 boards, side)
    except (OSError, ValueError, subprocess.TimeoutExpired) as error:
        print(f"v3 parity failed: {error}", file=sys.stderr)
        return 2
    if not report:
        parser.error("nothing to do: give --helper (or set NNUE_V3_EVAL) or --checkpoint")
    text = json.dumps(report, indent=2, sort_keys=True)
    if args.report is not None:
        args.report.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if report.get("parity", {}).get("status", "passed") == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["FLOAT_MEAN_DIFFERENCE", "QAT_MAX_DIFFERENCE", "REQUIRED_COVERAGE",
           "V3_PARITY_REPORT_KIND", "V3_PARITY_REPORT_VERSION", "build_gate_report",
           "dataset_sample", "float_integer_agreement", "helper_build_info",
           "parity_positions", "parse_helper_output", "run_helper", "run_v3_parity",
           "verify_v3_parity_report"]
