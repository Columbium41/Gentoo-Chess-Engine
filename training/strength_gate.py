#!/usr/bin/env python3
"""Compare an NNUE candidate with the champion and classical engine."""

import argparse
import hashlib
import json
import math
import re
import sys
import tempfile
from pathlib import Path

import chess
import chess.engine

from training import match
from training.artifacts import publish_artifacts, validate_artifact_paths
from training.nnue.network_manifest import verify_network_manifest
from training.nnue.parity import verify_parity_report
from training.uci_activation import verify_engine_activation
from training.run_record import build_run_record


ROOT = Path(__file__).resolve().parents[1]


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
        if network_path is not None:
            engine.configure({"NNUEFile": str(network_path.resolve())})
        engine.ping()
        activation = verify_engine_activation(
            engine, network_path, timeout=timeout_ms / 1000.0)
        identity = match.engine_identity(engine, engine_path)
        for position in positions:
            board = chess.Board(position["fen"])
            info = engine.analyse(board, chess.engine.Limit(depth=position["depth"]))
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
        return identity, activation, results
    finally:
        engine.quit()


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
        if item["stage"] == "long" and summary["raw_score"] < 0.5:
            reasons.append(f"{label} scored below 0.5")
    if {(item["stage"], item["opponent"]) for item in report.get("matches", [])} != {
        (stage, opponent) for stage in ("short", "long")
        for opponent in ("champion", "classical")
    }:
        reasons.append("four staged matches are required")
    if report.get("probe_error"):
        reasons.append(f"fixed-position probe failed: {report['probe_error']}")
    if report.get("match_error"):
        reasons.append(f"match execution failed: {report['match_error']}")
    return reasons


def run_gate(args, *, invocation=None, invocation_source="reconstructed"):
    candidate_manifest = args.candidate_manifest or args.candidate.with_suffix(".manifest.json")
    args.classical_engine = getattr(args, "classical_engine", None) or args.engine
    args.champion_engine = getattr(args, "champion_engine", None) or args.engine
    inputs = [path for path in (args.candidate, candidate_manifest, args.engine,
                 args.classical_engine, args.champion_engine,
                 getattr(args, "champion", None), getattr(args, "champion_manifest", None),
                 getattr(args, "validation", None), getattr(args, "positions", None),
                 getattr(args, "openings", None), getattr(args, "parity", None),
                 getattr(args, "integration_binary", None), getattr(args, "transition_binary", None)) if path]
    staged_results = [args.output.with_name(f"{args.output.stem}-{stage}-{opponent}.{suffix}")
                      for stage in ("short", "long") for opponent in ("champion", "classical")
                      for suffix in ("json", "pgn")]
    if (args.champion_record and
            args.champion_record.resolve() in {Path(path).resolve() for path in inputs if path} |
            {args.output.resolve(), *(path.resolve() for path in staged_results)}):
        raise ValueError("promotion record must differ from gate inputs, match outputs, and report")
    if args.output.resolve() in {Path(path).resolve() for path in inputs}:
        raise ValueError("gate report must differ from gate inputs")
    candidate = verify_network_manifest(args.candidate, candidate_manifest)
    champion_manifest = (args.champion_manifest or args.champion.with_suffix(".manifest.json")) if args.champion else None
    champion = verify_network_manifest(args.champion, champion_manifest) if args.champion else None
    for verified in (candidate, champion):
        if verified:
            inputs.extend(Path(reference["path"]) for reference in
                          (verified.get("checkpoint"), verified.get("dataset_manifest"),
                           verified.get("config_manifest"))
                          if isinstance(reference, dict) and reference.get("path"))
    validate_artifact_paths(inputs, [args.output, *staged_results,
                                     *([args.champion_record] if args.champion_record else [])])
    for path in (args.engine, args.classical_engine, args.champion_engine):
        if not path.is_file():
            raise ValueError(f"engine is not a file: {path}")
    validation = load_validation(args.validation, candidate)
    parity = verify_parity_report(
        args.parity, candidate_manifest,
        integration_binary=args.integration_binary,
        transition_binary=args.transition_binary,
        engine_binary=args.engine,
    )
    positions = load_positions(args.positions)
    report = {
        "run_record": build_run_record(
            tool="training.strength_gate",
            config={"positions": str(args.positions.resolve()), "openings": str(args.openings.resolve()),
                    "short_games": args.short_games, "long_games": args.long_games,
                    "short_depth": args.short_depth, "long_move_time_ms": args.long_move_time_ms,
                    "timeout_ms": args.timeout_ms, "max_plies": args.max_plies, "seed": args.seed},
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
                        Path(__file__).parent / "nnue/format.py"]),
        "schema_version": 1,
        "candidate": match.candidate_metadata(args.candidate, candidate_manifest),
        "champion": (match.candidate_metadata(args.champion, champion_manifest)
                     if champion else {"name": "classical"}),
        "validation": validation,
        "validation_identity": candidate["training"]["validation_identity"],
        "selection": candidate["training"]["selection"],
        "validation_path": str(args.validation.resolve()),
        "validation_sha256": sha256(args.validation),
        "parity": {"path": str(args.parity.resolve()), "sha256": sha256(args.parity),
                   "status": parity["status"],
                   "required_coverage_satisfied": parity["required_coverage_satisfied"],
                   "binaries": parity["binaries"], "engine": parity["engine"]},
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
                   "seed": args.seed},
        "positions": [], "matches": [],
    }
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
    parser.add_argument("--integration-binary", type=Path, required=True)
    parser.add_argument("--transition-binary", type=Path, required=True)
    parser.add_argument("--positions", type=Path, default=ROOT / "tools/match_positions.epd")
    parser.add_argument("--openings", type=Path, default=ROOT / "tools/opening_positions.epd")
    parser.add_argument("--short-games", type=match.positive_integer, default=4)
    parser.add_argument("--long-games", type=match.positive_integer, default=20)
    parser.add_argument("--short-depth", type=match.positive_integer, default=3)
    parser.add_argument("--long-move-time-ms", type=match.positive_integer, default=500)
    parser.add_argument("--timeout-ms", type=match.positive_integer, default=30000)
    parser.add_argument("--max-plies", type=match.positive_integer, default=512)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--champion-record", type=Path)
    actual_argv = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(actual_argv)
    args.classical_engine = args.classical_engine or args.engine
    args.champion_engine = args.champion_engine or args.engine
    try:
        report = run_gate(args, invocation=actual_argv, invocation_source="captured")
    except (OSError, UnicodeError, ValueError, KeyError) as error:
        print(f"strength gate failed: {error}", file=sys.stderr)
        return 2
    print(f"{report['decision']}: {args.output}")
    return 0 if report["decision"] == "promote" else 1


if __name__ == "__main__":
    raise SystemExit(main())
