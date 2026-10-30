#!/usr/bin/env python3
"""Compare an NNUE candidate with the champion and classical engine.

A weight-format v3 candidate (header version 3) is detected from the file and
its ``--parity`` must be a gate-grade ``training.nnue.parity_v3`` report,
checked by ``verify_v3_parity_report``; ``--integration-binary`` and
``--transition-binary`` are then not used (they stay required for v1/v2), and
``--v3-helper`` optionally pins the ``nnue_v3_eval`` binary the report used.
"""

import argparse
import hashlib
import json
import math
import os
import re
import sys
import tempfile
from pathlib import Path

import chess
import chess.engine

from training import match
from training.artifacts import publish_artifacts, validate_artifact_paths
from training.nnue.network_manifest import verify_network_manifest
from training.nnue.format_v3 import V3_VERSION, file_version
from training.nnue.parity import verify_parity_report
from training.nnue.parity_v3 import verify_v3_parity_report
from training.uci_activation import (
    EvaluatorFallbackError, check_info_for_fallback, classical_option,
    verify_engine_activation, verify_no_runtime_fallback)
from training.run_record import build_run_record


ROOT = Path(__file__).resolve().parents[1]
SPRT_ALPHA = 0.05
SPRT_DEPTH = 64
MAX_FAILURE_MESSAGE = 2000


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _slot_identity(payload):
    config = payload["config"]
    identity = {
        "engines": {name: {"path": config[name],
                           "sha256": sha256(Path(config[name]))}
                    for name in ("engine_a", "engine_b")},
        "evaluators": payload["config"]["evaluators"],
        "depth": config["depth"], "move_time_ms": config["move_time_ms"],
        "max_plies": config["max_plies"], "own_book": config["own_book"],
        "schedule_sha256": payload["schedule"]["schedule_sha256"],
    }
    return hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode()).hexdigest()


def load_positions(path):
    positions = []
    for number, raw in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        fen = line.split(";", 1)[0].strip()
        identifier = re.search(r'\bid\s+"([^"]+)"', line)
        best_move = re.search(r"\bbm\s+(\S+?);", line)
        depth = re.search(r"\bdepth\s+(\d+);", line)
        if not identifier or not best_move or not depth or int(depth.group(1)) < 1:
            raise ValueError(f"{path}:{number}: expected id, bm, and positive depth")
        try:
            board = chess.Board(fen)
            move = chess.Move.from_uci(best_move.group(1))
        except ValueError as error:
            raise ValueError(f"{path}:{number}: invalid FEN or best move") from error
        if not board.is_valid():
            raise ValueError(f"{path}:{number}: invalid board")
        if move not in board.legal_moves:
            raise ValueError(f"{path}:{number}: illegal best move")
        positions.append({"id": identifier.group(1), "fen": board.fen(),
                          "best_move": move.uci(), "depth": int(depth.group(1))})
    if not positions:
        raise ValueError(f"{path}: fixed suite is empty")
    return positions


def _canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    ensure_ascii=False, allow_nan=False).encode("utf-8")).hexdigest()


def load_validation(path, candidate_manifest):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    training = candidate_manifest.get("training")
    identity = training.get("validation_identity") if isinstance(training, dict) else None
    selection = training.get("selection") if isinstance(training, dict) else None
    checkpoint_identity = candidate_manifest.get("checkpoint")
    if not isinstance(identity, dict) or not isinstance(selection, dict):
        raise ValueError("candidate manifest is missing selected validation identity or selection history")
    if not isinstance(checkpoint_identity, dict):
        raise ValueError("candidate manifest is missing checkpoint identity")
    checkpoint_path = Path(checkpoint_identity.get("path", ""))
    if not checkpoint_path.is_file() or sha256(checkpoint_path) != checkpoint_identity.get("sha256"):
        raise ValueError("candidate checkpoint file does not match manifest identity")
    if data.get("checkpoint_sha256") != sha256(checkpoint_path):
        raise ValueError("validation metrics checkpoint hash does not match selected checkpoint")
    if data.get("config_sha256") != training.get("config_sha256") or identity.get("config_sha256") != training.get("config_sha256"):
        raise ValueError("validation metrics training config does not match candidate")
    if data.get("dataset_manifest_sha256") != training.get("dataset_manifest_sha256"):
        raise ValueError("validation metrics dataset manifest does not match candidate")
    for key in ("validation_dataset_sha256", "count", "metric_version",
                "evaluation_config", "evaluation_config_sha256", "epoch"):
        if data.get(key) != identity.get(key):
            raise ValueError(f"validation metrics {key} does not match selected checkpoint")
    evaluation = data.get("evaluation_config")
    if (not isinstance(evaluation, dict) or data.get("evaluation_config_sha256") != _canonical_hash(evaluation)
            or identity.get("evaluation_config_sha256") != _canonical_hash(evaluation)):
        raise ValueError("validation evaluation configuration hash is invalid")
    if (data.get("metric_version") != 2 or identity.get("metric_version") != 2 or
            data.get("epoch") != selection.get("epoch") or identity.get("epoch") != selection.get("epoch")):
        raise ValueError("validation metrics epoch or metric version does not match selection")
    metrics = data.get("metrics")
    if not isinstance(metrics, dict) or metrics.get("metric_version") != 2 or not isinstance(metrics.get("count"), int) or metrics["count"] < 1:
        raise ValueError("validation metrics are incomplete")
    for key in ("mse", "sign_accuracy", "calibration_error"):
        value = metrics.get(key)
        if not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError("validation metrics are incomplete")
    if (metrics["mse"] < 0 or metrics["calibration_error"] < 0 or
            not 0 <= metrics["sign_accuracy"] <= 1):
        raise ValueError("validation metrics are out of range")
    if metrics["count"] != data["count"]:
        raise ValueError("validation metric count does not match selected validation split")
    criterion = selection.get("criterion")
    history = selection.get("history")
    row = next((entry for entry in history if isinstance(entry, dict) and
                entry.get("epoch") == selection["epoch"]), None) if isinstance(history, list) else None
    if (not criterion or row is None or row.get("validation") != metrics or
            data.get("selection_metric") != criterion):
        raise ValueError("validation metrics do not match declared checkpoint-selection history")
    try:
        import torch
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    except Exception as error:
        raise ValueError(f"cannot inspect selected checkpoint metadata: {error}") from error
    metadata = checkpoint.get("metadata", {}) if isinstance(checkpoint, dict) else {}
    if (not isinstance(checkpoint, dict) or checkpoint.get("epoch") != selection["epoch"] or
            checkpoint.get("config") != training.get("config") or
            checkpoint.get("dataset_manifest_sha256") != training.get("dataset_manifest_sha256") or
            metadata.get("validation_identity") != identity or metadata.get("selection") != selection):
        raise ValueError("selected checkpoint contents do not match manifest selection identity")
    return metrics


def probe(engine_path, network_path, positions, timeout_ms):
    results = []
    engine = chess.engine.SimpleEngine.popen_uci(str(engine_path), timeout=timeout_ms / 1000)
    try:
        options = ({"NNUEFile": str(network_path.resolve())}
                   if network_path is not None else classical_option(engine))
        if options:
            engine.configure(options)
        engine.ping()
        activation = verify_engine_activation(
            engine, network_path, timeout=timeout_ms / 1000.0)
        identity = match.engine_identity(engine, engine_path)
        for position in positions:
            board = chess.Board(position["fen"])
            info = engine.analyse(board, chess.engine.Limit(depth=position["depth"]))
            if network_path is not None:
                check_info_for_fallback(info)
            pv = info.get("pv", [])
            move = pv[0].uci() if pv else None
            if move is None or pv[0] not in board.legal_moves:
                raise ValueError(f"{position['id']}: engine returned no legal principal variation")
            score = info.get("score")
            if score is None:
                raise ValueError(f"{position['id']}: engine returned no score")
            if info.get("depth") != position["depth"] or not isinstance(info.get("nodes"), int) or info["nodes"] < 1:
                raise ValueError(f"{position['id']}: search did not complete requested depth with nodes")
            score = score.pov(board.turn)
            mate = score.mate()
            units = "integer_runtime_score" if network_path is not None else "classical_centipawns"
            results.append({"move": move,
                            "score": ({"kind": "mate", "mate_in_moves": mate, "units": "mate_moves"}
                                      if mate is not None else
                                      {"kind": "raw_score", "value": score.score(), "units": units}),
                            "depth": info["depth"], "nodes": info["nodes"]})
        if network_path is not None:
            # Cumulative isready counter catches fallbacks missed per search.
            verify_no_runtime_fallback(engine, timeout=timeout_ms / 1000.0)
        return identity, activation, results
    finally:
        engine.quit()


def _sprt_rejection_reasons(item):
    """Reasons from the champion SPRT stage; only H1 passes."""
    label = "SPRT match against champion"
    if not item:
        return [f"{label} did not run"]
    summary = item["summary"]
    reasons = []
    for key, name in (("crashes", "crashes"), ("illegal_moves", "illegal moves"),
                      ("time_forfeits", "time forfeits")):
        if summary.get(key, 0):
            reasons.append(f"{label} had {name}")
    count = summary.get("evaluator_fallbacks", 0)
    if count or summary.get("evidence_valid") is False:
        reasons.append(f"{label} had {count} game(s) with NNUE runtime fallback; "
                       "evidence is contaminated")
    sprt = summary.get("sprt") or {}
    outcome = sprt.get("outcome")
    detail = (f"LLR {sprt.get('llr', float('nan')):.3f} in "
              f"[{sprt.get('lower_bound', float('nan')):.3f}, "
              f"{sprt.get('upper_bound', float('nan')):.3f}] after "
              f"{sprt.get('games_used')} games")
    if outcome == "H0":
        reasons.append(f"{label} accepted H0 (candidate not stronger than champion): {detail}")
    elif outcome == "inconclusive":
        reasons.append(f"{label} was inconclusive at the game cap: {detail}")
    elif outcome != "H1":
        reasons.append(f"{label} has no valid SPRT outcome")
    return reasons


def rejection_reasons(report):
    reasons = []
    if not report.get("validation"):
        reasons.append("validation metrics missing")
    for position in report.get("positions", []):
        for opponent in ("champion", "classical"):
            if (position[opponent]["move"] == position["best_move"] and
                    position["candidate"]["move"] != position["best_move"]):
                reasons.append(f"tactical regression: {position['id']} against {opponent}")
    for item in report.get("matches", []):
        label = f"{item['stage']} match against {item['opponent']}"
        summary = item["summary"]
        for key, name in (("crashes", "crashes"), ("illegal_moves", "illegal moves"),
                          ("time_forfeits", "time forfeits")):
            if summary.get(key, 0):
                reasons.append(f"{label} had {name}")
        if (item["stage"] == "long" and summary["raw_score"] < 0.5 and
                not (item["opponent"] == "champion" and report.get("champion_sprt"))):
            reasons.append(f"{label} scored below 0.5")
    if {(item["stage"], item["opponent"]) for item in report.get("matches", [])} != {
        (stage, opponent) for stage in ("short", "long")
        for opponent in ("champion", "classical")
    }:
        reasons.append("four staged matches are required")
    if report.get("evaluator_fallback"):
        reasons.append("NNUE runtime fallback during fixed-position probe; "
                       f"evidence is contaminated: {report['evaluator_fallback']['error']}")
    for item in report.get("matches", []):
        count = item["summary"].get("evaluator_fallbacks", 0)
        if count or item["summary"].get("evidence_valid") is False:
            reasons.append(f"{item['stage']} match against {item['opponent']} had "
                           f"{count} game(s) with NNUE runtime fallback; evidence is contaminated")
    if report.get("champion_sprt"):
        reasons.extend(_sprt_rejection_reasons(report.get("sprt_champion")))
    if report.get("probe_error"):
        reasons.append(f"fixed-position probe failed: {report['probe_error']}")
    if report.get("match_error"):
        reasons.append(f"match execution failed: {report['match_error']}")
    return reasons


def is_v3_network(path):
    """True when ``path`` is an NNUE file whose header says weight format v3."""
    try:
        return file_version(Path(path)) == V3_VERSION
    except OSError:
        return False


def _v3_parity_record(path, parity):
    return {"path": str(Path(path).resolve()), "sha256": sha256(path),
            "format_version": 3, "kind": parity["kind"],
            "report_sha256": parity["report_sha256"], "status": parity["status"],
            "required_coverage_satisfied": parity["required_coverage_satisfied"],
            "positions": parity["parity"]["positions"],
            "coverage": parity["parity"]["coverage"],
            "float_vs_integer": parity["float_vs_integer"],
            "tolerances": parity["tolerances"],
            "binaries": {"v3_helper": {"path": parity["helper"]["path"],
                                       "sha256": parity["helper"]["sha256"]}},
            "helper_build": parity["helper"]["build"], "engine": parity["engine"]}


def _file_identity(path):
    try:
        path = Path(path)
        return {"path": str(path.resolve()),
                "sha256": sha256(path) if path.is_file() else None}
    except OSError:
        return {"path": str(path), "sha256": None}


def _publish_preflight_failure(args, invocation, invocation_source, step, error,
                               inputs, candidate_manifest, staged_results):
    """Publish a bounded blocked record for a failed prerequisite.

    The record is only written when the requested report path is safe: it
    must not alias any known input (including references read best-effort from
    the manifests), must not be a directory, and any prior file there must be
    writable. Otherwise the original error propagates and prior evidence stays.
    Never writes a champion record or touches inputs.
    """
    references = list(inputs)
    for manifest in (candidate_manifest, getattr(args, "champion_manifest", None)):
        try:
            data = json.loads(Path(manifest).read_text(encoding="utf-8"))
            references.extend(Path(item["path"]) for item in
                              (data.get("checkpoint"), data.get("dataset_manifest"),
                               data.get("config_manifest"))
                              if isinstance(item, dict) and isinstance(item.get("path"), str))
        except (OSError, ValueError, AttributeError, TypeError):
            pass
    output = args.output
    try:
        validate_artifact_paths(references, [output, *staged_results,
                                             *([args.champion_record] if args.champion_record else [])])
    except ValueError:
        raise error
    if output.is_dir() or (output.exists() and not os.access(output, os.W_OK)):
        raise error
    message = f"{type(error).__name__}: {error}"
    if len(message) > MAX_FAILURE_MESSAGE:
        message = message[:MAX_FAILURE_MESSAGE] + "...[truncated]"
    names = ("engine", "classical_engine", "champion_engine", "candidate",
             "candidate_manifest", "champion", "champion_manifest", "validation",
             "parity", "integration_binary", "transition_binary", "v3_helper", "positions",
             "openings")
    values = {"candidate_manifest": candidate_manifest}
    identities = {}
    for name in names:
        path = values.get(name, getattr(args, name, None))
        if path:
            identities[name] = _file_identity(path)
    record = {
        "schema_version": 1,
        "record_type": "gate_preflight_failure",
        "decision": "blocked",
        "failed_prerequisite": step,
        "error": message,
        "rejection_reasons": [f"preflight failed at {step}: {message}"],
        "invocation": {"argv": list(invocation) if invocation is not None else None,
                       "source": invocation_source},
        "identities": identities,
        "output": str(output.resolve()),
        "replaced_prior_report_sha256": sha256(output) if output.is_file() else None,
        "champion_record_updated": False,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".strength-gate-", dir=output.parent) as temporary:
        stage = Path(temporary) / output.name
        stage.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        publish_artifacts([(stage, output)], manifest_last=output)
    return record


def run_gate(args, *, invocation=None, invocation_source="reconstructed"):
    candidate_manifest = args.candidate_manifest or args.candidate.with_suffix(".manifest.json")
    args.classical_engine = getattr(args, "classical_engine", None) or args.engine
    args.champion_engine = getattr(args, "champion_engine", None) or args.engine
    sprt_bounds = getattr(args, "champion_sprt", None)
    sprt_openings = getattr(args, "champion_sprt_openings", None) or ROOT / "tools/search_ab_openings.epd"
    if sprt_bounds and not getattr(args, "champion", None):
        raise ValueError("--champion-sprt requires --champion")
    # Default 1 adds no match flag or config key, so gate output is unchanged.
    concurrency = getattr(args, "concurrency", 1)
    concurrency_flags = ["--concurrency", str(concurrency)] if concurrency != 1 else []
    inputs = [path for path in (args.candidate, candidate_manifest, args.engine,
                 args.classical_engine, args.champion_engine,
                 getattr(args, "champion", None), getattr(args, "champion_manifest", None),
                 getattr(args, "validation", None), getattr(args, "positions", None),
                 getattr(args, "openings", None), getattr(args, "parity", None),
                 sprt_openings if sprt_bounds else None,
                 getattr(args, "integration_binary", None), getattr(args, "transition_binary", None),
                 getattr(args, "v3_helper", None)) if path]
    staged_results = [args.output.with_name(f"{args.output.stem}-{stage}-{opponent}.{suffix}")
                      for stage in ("short", "long") for opponent in ("champion", "classical")
                      for suffix in ("json", "pgn")]
    if sprt_bounds:
        staged_results += [args.output.with_name(f"{args.output.stem}-sprt-champion.{suffix}")
                           for suffix in ("json", "pgn")]
    if (args.champion_record and
            args.champion_record.resolve() in {Path(path).resolve() for path in inputs if path} |
            {args.output.resolve(), *(path.resolve() for path in staged_results)}):
        raise ValueError("promotion record must differ from gate inputs, match outputs, and report")
    if args.output.resolve() in {Path(path).resolve() for path in inputs}:
        raise ValueError("gate report must differ from gate inputs")
    v3 = is_v3_network(args.candidate)
    step = "candidate_manifest"
    try:
        candidate = verify_network_manifest(args.candidate, candidate_manifest)
        step = "champion_manifest"
        champion_manifest = (args.champion_manifest or args.champion.with_suffix(".manifest.json")) if args.champion else None
        champion = verify_network_manifest(args.champion, champion_manifest) if args.champion else None
        for verified in (candidate, champion):
            if verified:
                inputs.extend(Path(reference["path"]) for reference in
                              (verified.get("checkpoint"), verified.get("dataset_manifest"),
                               verified.get("config_manifest"))
                              if isinstance(reference, dict) and reference.get("path"))
        step = "input_artifact_paths"
        validate_artifact_paths(inputs, [args.output, *staged_results,
                                         *([args.champion_record] if args.champion_record else [])])
        step = "engine_files"
        for path in (args.engine, args.classical_engine, args.champion_engine):
            if not path.is_file():
                raise ValueError(f"engine is not a file: {path}")
        step = "validation_metrics"
        validation = load_validation(args.validation, candidate)
        step = "parity"
        if v3:
            parity = verify_v3_parity_report(
                args.parity, candidate_manifest,
                helper_binary=getattr(args, "v3_helper", None), engine_binary=args.engine)
            parity_record = _v3_parity_record(args.parity, parity)
        else:
            parity = verify_parity_report(
                args.parity, candidate_manifest,
                integration_binary=args.integration_binary,
                transition_binary=args.transition_binary,
                engine_binary=args.engine,
            )
            parity_record = {"path": str(args.parity.resolve()), "sha256": sha256(args.parity),
                             "status": parity["status"],
                             "required_coverage_satisfied": parity["required_coverage_satisfied"],
                             "binaries": parity["binaries"], "engine": parity["engine"]}
        step = "positions"
        positions = load_positions(args.positions)
        step = "report_inputs"
        sprt_config = None
        if sprt_bounds:
            sprt_config = {
                "elo0": sprt_bounds[0], "elo1": sprt_bounds[1], "alpha": SPRT_ALPHA,
                "beta": SPRT_ALPHA, "games": args.champion_sprt_games,
                "tc": args.champion_sprt_tc, "depth": SPRT_DEPTH,
                "openings": str(sprt_openings.resolve()),
                "openings_sha256": sha256(sprt_openings), "paired_openings": True,
                "seed": args.seed}
        report = {
            "run_record": build_run_record(
                tool="training.strength_gate",
                config={"positions": str(args.positions.resolve()), "openings": str(args.openings.resolve()),
                        "short_games": args.short_games, "long_games": args.long_games,
                        "short_depth": args.short_depth, "long_move_time_ms": args.long_move_time_ms,
                        "timeout_ms": args.timeout_ms, "max_plies": args.max_plies, "seed": args.seed,
                        **({"concurrency": concurrency} if concurrency != 1 else {}),
                        **({"champion_sprt": sprt_config} if sprt_config else {})},
                seed=args.seed, input_paths={f"input_{i}": Path(path) for i, path in enumerate(inputs)},
                invocation=invocation, invocation_source=invocation_source,
                code_paths=[Path(__file__), Path(__file__).parent / "match.py",
                            Path(__file__).parent / "artifacts.py", Path(__file__).parent / "run_record.py",
                            Path(__file__).parent / "uci_activation.py",
                            Path(__file__).parent / "nnue/network_manifest.py",
                            Path(__file__).parent / "nnue/parity.py",
                            Path(__file__).parent / "nnue/export.py",
                            Path(__file__).parent / "nnue/model.py",
                            Path(__file__).parent / "nnue/features.py",
                            Path(__file__).parent / "nnue/dataset.py",
                            Path(__file__).parent / "nnue/spec.py",
                            Path(__file__).parent / "nnue/format.py",
                            *([Path(__file__).parent / f"nnue/{name}.py" for name in
                               ("parity_v3", "format_v3", "v3_reference", "features_v3",
                                "model_v3")] if v3 else [])]),
            "schema_version": 1,
            "candidate": match.candidate_metadata(args.candidate, candidate_manifest),
            "champion": (match.candidate_metadata(args.champion, champion_manifest)
                         if champion else {"name": "classical"}),
            "validation": validation,
            "validation_identity": candidate["training"]["validation_identity"],
            "selection": candidate["training"]["selection"],
            "validation_path": str(args.validation.resolve()),
            "validation_sha256": sha256(args.validation),
            "parity": parity_record,
            "engines": {name: {"path": str(path.resolve()), "sha256": sha256(path)}
                        for name, path in (("candidate", args.engine),
                                           ("champion", args.champion_engine),
                                           ("classical", args.classical_engine))},
            "config": {"positions": str(args.positions.resolve()),
                       "positions_sha256": sha256(args.positions),
                       "openings": str(args.openings.resolve()),
                       "openings_sha256": sha256(args.openings),
                       "short_games": args.short_games, "long_games": args.long_games,
                       "short_depth": args.short_depth,
                       "long_move_time_ms": args.long_move_time_ms,
                       "timeout_ms": args.timeout_ms, "max_plies": args.max_plies,
                       "seed": args.seed,
                       **({"concurrency": concurrency} if concurrency != 1 else {}),
                       **({"champion_sprt": sprt_config} if sprt_config else {})},
            "positions": [], "matches": [],
            **({"champion_sprt": sprt_config} if sprt_config else {}),
        }
    except (OSError, UnicodeError, ValueError, KeyError) as error:
        return _publish_preflight_failure(args, invocation, invocation_source, step, error,
                                          inputs, candidate_manifest, staged_results)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    staged_files = []
    with tempfile.TemporaryDirectory(prefix=".strength-gate-", dir=args.output.parent) as temporary:
        staging = Path(temporary)
        try:
            probes = {}
            for name, engine_path, network_path in (
                ("candidate", args.engine, args.candidate),
                ("champion", args.champion_engine, args.champion),
                ("classical", args.classical_engine, None),
            ):
                identity, activation, probes[name] = probe(engine_path, network_path, positions, args.timeout_ms)
                report["engines"][name]["identity"] = identity
                report["engines"][name]["activation"] = activation
            report["positions"] = [{**position, **{name: probes[name][index]
                                                   for name in probes}}
                                   for index, position in enumerate(positions)]
        except Exception as error:
            if isinstance(error, EvaluatorFallbackError):
                report["evaluator_fallback"] = {"stage": "probe",
                                                "error": f"{type(error).__name__}: {error}"}
            report["probe_error"] = f"{type(error).__name__}: {error}"

        if not report.get("probe_error"):
            for stage, games, limit_flag, limit in (
                ("short", args.short_games, "--depth", args.short_depth),
                ("long", args.long_games, "--move-time-ms", args.long_move_time_ms),
            ):
                for opponent, engine_path, network_path, manifest_path in (
                    ("champion", args.champion_engine, args.champion, champion_manifest),
                    ("classical", args.classical_engine, None, None),
                ):
                    final_output = args.output.with_name(f"{args.output.stem}-{stage}-{opponent}.json")
                    output = staging / final_output.name
                    command = ["--engine-a", str(args.engine), "--engine-b", str(engine_path),
                               "--engine-a-nnue-file", str(args.candidate),
                               "--engine-a-nnue-manifest", str(candidate_manifest),
                               "--games", str(games), limit_flag, str(limit),
                               "--timeout-ms", str(args.timeout_ms),
                               "--max-plies", str(args.max_plies),
                               "--seed", str(args.seed), "--openings", str(args.openings),
                               "--paired-openings", "--own-book", "false",
                               "--output", str(output)]
                    if stage == "long":
                        command += ["--depth", "99"]
                    command += concurrency_flags
                    if network_path:
                        command += ["--engine-b-nnue-file", str(network_path),
                                    "--engine-b-nnue-manifest", str(manifest_path)]
                    try:
                        payload = match.run_match(match.build_parser().parse_args(command),
                                                  invocation=command,
                                                  invocation_source="captured")
                        final_pgn = final_output.with_suffix(".pgn")
                        staged_files.extend(((output, final_output),
                                             (output.with_suffix(".pgn"), final_pgn)))
                        report["matches"].append({
                            "stage": stage, "opponent": opponent,
                            "result_path": str(final_output.resolve()),
                            "result_sha256": sha256(output),
                            "pgn_path": str(final_pgn.resolve()),
                            "pgn_sha256": sha256(output.with_suffix(".pgn")),
                            "config": payload["config"], "summary": payload["summary"],
                            "schedule": payload["schedule"],
                            "evidence_slot_sha256": _slot_identity(payload),
                        })
                    except (OSError, ValueError, SystemExit) as error:
                        report["match_error"] = f"{stage} against {opponent}: {error}"
                        break
                if report.get("match_error"):
                    break
        if sprt_config and not report.get("probe_error") and not report.get("match_error"):
            final_output = args.output.with_name(f"{args.output.stem}-sprt-champion.json")
            output = staging / final_output.name
            command = ["--engine-a", str(args.engine), "--engine-b", str(args.champion_engine),
                       "--engine-a-nnue-file", str(args.candidate),
                       "--engine-a-nnue-manifest", str(candidate_manifest),
                       "--engine-b-nnue-file", str(args.champion),
                       "--engine-b-nnue-manifest", str(champion_manifest),
                       "--games", str(sprt_config["games"]), "--depth", str(SPRT_DEPTH),
                       "--tc", sprt_config["tc"],
                       "--timeout-ms", str(args.timeout_ms),
                       "--max-plies", str(args.max_plies),
                       "--seed", str(args.seed), "--openings", str(sprt_openings),
                       "--paired-openings", "--own-book", "false",
                       f"--sprt={sprt_bounds[0]!r},{sprt_bounds[1]!r}",
                       "--sprt-alpha", str(SPRT_ALPHA), "--sprt-beta", str(SPRT_ALPHA),
                       "--output", str(output)] + concurrency_flags
            try:
                payload = match.run_match(match.build_parser().parse_args(command),
                                          invocation=command, invocation_source="captured")
                final_pgn = final_output.with_suffix(".pgn")
                staged_files.extend(((output, final_output),
                                     (output.with_suffix(".pgn"), final_pgn)))
                summary = payload["summary"]
                sprt = summary.get("sprt") or {}
                counts = {"wins": summary["engine_a_wins"], "draws": summary["draws"],
                          "losses": summary["engine_b_wins"]}
                report["sprt_champion"] = {
                    "stage": "sprt", "opponent": "champion",
                    "result_path": str(final_output.resolve()),
                    "result_sha256": sha256(output),
                    "pgn_path": str(final_pgn.resolve()),
                    "pgn_sha256": sha256(output.with_suffix(".pgn")),
                    "flags": command, "config": payload["config"], "summary": summary,
                    "schedule": payload["schedule"],
                    "wdl": counts, "score": summary["raw_score"],
                    "llr": sprt.get("llr"), "lower_bound": sprt.get("lower_bound"),
                    "upper_bound": sprt.get("upper_bound"), "outcome": sprt.get("outcome"),
                    "games": sprt.get("games_used"),
                }
            except (OSError, ValueError, SystemExit) as error:
                report["match_error"] = f"sprt against champion: {error}"
        unique_slots = {}
        for item in report["matches"]:
            identity = item["evidence_slot_sha256"]
            unique_slots.setdefault(identity, []).append(f"{item['stage']}/{item['opponent']}")
        report["evidence_slots"] = {
            "total": len(report["matches"]), "unique": len(unique_slots),
            "repeated": len(report["matches"]) - len(unique_slots),
            "groups": [{"identity_sha256": key, "slots": slots}
                       for key, slots in unique_slots.items() if len(slots) > 1],
        }
        report["rejection_reasons"] = rejection_reasons(report)
        report["decision"] = "promote" if not report["rejection_reasons"] else "reject"
        report_stage = staging / args.output.name
        report_stage.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n",
                                 encoding="utf-8")
        if report["decision"] == "promote" and args.champion_record:
            record_stage = staging / args.champion_record.name
            record_stage.write_text(json.dumps({"candidate": report["candidate"],
                                                "gate_report": str(args.output.resolve()),
                                                "gate_report_sha256": sha256(report_stage)},
                                               indent=2, sort_keys=True) + "\n", encoding="utf-8")
            staged_files.append((record_stage, args.champion_record))
        staged_files.append((report_stage, args.output))
        publish_artifacts(staged_files, manifest_last=args.output)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--classical-engine", type=Path)
    parser.add_argument("--champion-engine", type=Path)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--candidate-manifest", type=Path)
    parser.add_argument("--champion", type=Path)
    parser.add_argument("--champion-manifest", type=Path)
    parser.add_argument("--validation", type=Path, required=True)
    parser.add_argument("--parity", type=Path, required=True)
    parser.add_argument("--integration-binary", type=Path,
                        help="v1/v2 parity helper (required unless the candidate is v3)")
    parser.add_argument("--transition-binary", type=Path,
                        help="v1/v2 parity helper (required unless the candidate is v3)")
    parser.add_argument("--v3-helper", type=Path,
                        help="v3 only: nnue_v3_eval binary the parity report must have used")
    parser.add_argument("--positions", type=Path, default=ROOT / "tools/match_positions.epd")
    parser.add_argument("--openings", type=Path, default=ROOT / "tools/opening_positions.epd")
    parser.add_argument("--short-games", type=match.positive_integer, default=4)
    parser.add_argument("--long-games", type=match.positive_integer, default=20)
    parser.add_argument("--short-depth", type=match.positive_integer, default=3)
    parser.add_argument("--long-move-time-ms", type=match.positive_integer, default=500)
    parser.add_argument("--timeout-ms", type=match.positive_integer, default=30000)
    parser.add_argument("--max-plies", type=match.positive_integer, default=512)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--concurrency", type=match.positive_integer, default=1, metavar="N",
                        help="games played at once in every match stage (training.match "
                             "--concurrency); keep N within the performance cores, 3-4 "
                             "on an M1")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--champion-record", type=Path)
    parser.add_argument("--champion-sprt", type=match.sprt_bounds, metavar="ELO0,ELO1",
                        help="decide champion strength by an SPRT match instead of the "
                             "long-stage 0.5 threshold; only H1 passes")
    parser.add_argument("--champion-sprt-games", type=match.positive_integer, default=1000)
    parser.add_argument("--champion-sprt-tc", type=match.time_control, default=(8.0, 0.08),
                        metavar="BASE+INC")
    parser.add_argument("--champion-sprt-openings", type=Path,
                        default=ROOT / "tools/search_ab_openings.epd")
    actual_argv = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(actual_argv)
    if not is_v3_network(args.candidate):
        missing = [flag for flag, value in (("--integration-binary", args.integration_binary),
                                            ("--transition-binary", args.transition_binary))
                   if value is None]
        if missing:
            parser.error(f"the following arguments are required: {', '.join(missing)}")
        if args.v3_helper is not None:
            parser.error("--v3-helper is only for v3 candidates")
    args.classical_engine = args.classical_engine or args.engine
    args.champion_engine = args.champion_engine or args.engine
    base, inc = args.champion_sprt_tc
    args.champion_sprt_tc = f"{base:g}+{inc:g}"
    try:
        report = run_gate(args, invocation=actual_argv, invocation_source="captured")
    except (OSError, UnicodeError, ValueError, KeyError) as error:
        print(f"strength gate failed: {error}", file=sys.stderr)
        return 2
    if report["decision"] == "blocked":
        print(f"strength gate blocked at {report['failed_prerequisite']}: {report['error']}; "
              f"failure record: {args.output}", file=sys.stderr)
        return 2
    print(f"{report['decision']}: {args.output}")
    return 0 if report["decision"] == "promote" else 1


if __name__ == "__main__":
    raise SystemExit(main())
