#!/usr/bin/env python3
"""Compare an NNUE candidate with the champion and classical engine."""

import argparse
import hashlib
import json
import math
import re
import sys
from pathlib import Path

import chess
import chess.engine

from training import match
from training.nnue.network_manifest import verify_network_manifest


ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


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
        if move not in board.legal_moves:
            raise ValueError(f"{path}:{number}: illegal best move")
        positions.append({"id": identifier.group(1), "fen": board.fen(),
                          "best_move": move.uci(), "depth": int(depth.group(1))})
    if not positions:
        raise ValueError(f"{path}: fixed suite is empty")
    return positions


def load_validation(path, dataset_hash):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("dataset_manifest_sha256") != dataset_hash:
        raise ValueError("validation dataset hash does not match candidate network")
    metrics = data.get("validation")
    if not isinstance(metrics, dict) or not isinstance(metrics.get("count"), int) or metrics["count"] < 1:
        raise ValueError("validation metrics are incomplete")
    for key in ("mse", "sign_accuracy", "calibration_error"):
        value = metrics.get(key)
        if not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError("validation metrics are incomplete")
    if (metrics["mse"] < 0 or metrics["calibration_error"] < 0 or
            not 0 <= metrics["sign_accuracy"] <= 1):
        raise ValueError("validation metrics are out of range")
    return metrics


def probe(engine_path, network_path, positions, timeout_ms):
    results = []
    engine = chess.engine.SimpleEngine.popen_uci(str(engine_path), timeout=timeout_ms / 1000)
    try:
        if network_path is not None:
            engine.configure({"NNUEFile": str(network_path.resolve())})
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
            results.append({"move": move, "score_cp": score.pov(board.turn).score(mate_score=30000),
                            "depth": info.get("depth"), "nodes": info.get("nodes")})
        return identity, results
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


def run_gate(args):
    candidate_manifest = args.candidate_manifest or args.candidate.with_suffix(".manifest.json")
    inputs = (args.candidate, candidate_manifest, args.engine,
                 args.classical_engine, args.champion_engine,
                 getattr(args, "champion", None), getattr(args, "champion_manifest", None),
                 getattr(args, "validation", None), getattr(args, "positions", None),
                 getattr(args, "openings", None))
    input_paths = {path.resolve() for path in inputs if path}
    if args.output.resolve() in input_paths:
        raise ValueError("gate report must differ from gate inputs")
    if (args.champion_record and
            args.champion_record.resolve() in input_paths | {args.output.resolve()}):
        raise ValueError("promotion record must differ from gate inputs and report")
    for path in (args.engine, args.classical_engine, args.champion_engine):
        if not path.is_file():
            raise ValueError(f"engine is not a file: {path}")
    candidate = verify_network_manifest(args.candidate, candidate_manifest)
    champion_manifest = (args.champion_manifest or args.champion.with_suffix(".manifest.json")) if args.champion else None
    champion = verify_network_manifest(args.champion, champion_manifest) if args.champion else None
    validation = load_validation(args.validation, candidate["training"]["dataset_manifest_sha256"])
    positions = load_positions(args.positions)
    report = {
        "schema_version": 1,
        "candidate": match.candidate_metadata(args.candidate, candidate_manifest),
        "champion": (match.candidate_metadata(args.champion, champion_manifest)
                     if champion else {"name": "classical"}),
        "validation": validation,
        "validation_path": str(args.validation.resolve()),
        "validation_sha256": sha256(args.validation),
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
    try:
        probes = {}
        for name, engine_path, network_path in (
            ("candidate", args.engine, args.candidate),
            ("champion", args.champion_engine, args.champion),
            ("classical", args.classical_engine, None),
        ):
            identity, probes[name] = probe(engine_path, network_path, positions, args.timeout_ms)
            report["engines"][name]["identity"] = identity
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
                output = args.output.with_name(f"{args.output.stem}-{stage}-{opponent}.json")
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
                    payload = match.run_match(match.build_parser().parse_args(command))
                    report["matches"].append({"stage": stage, "opponent": opponent,
                                              "result_path": str(output.resolve()),
                                              "result_sha256": sha256(output),
                                              "pgn_path": str(output.with_suffix(".pgn").resolve()),
                                              "config": payload["config"],
                                              "summary": payload["summary"]})
                except (OSError, ValueError, SystemExit) as error:
                    report["match_error"] = f"{stage} against {opponent}: {error}"
                    break
            if report.get("match_error"):
                break
    report["rejection_reasons"] = rejection_reasons(report)
    report["decision"] = "promote" if not report["rejection_reasons"] else "reject"
    args.output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if report["decision"] == "promote" and args.champion_record:
        args.champion_record.parent.mkdir(parents=True, exist_ok=True)
        args.champion_record.write_text(json.dumps({"candidate": report["candidate"],
                                                   "gate_report": str(args.output.resolve()),
                                                   "gate_report_sha256": sha256(args.output)},
                                                  indent=2, sort_keys=True) + "\n", encoding="utf-8")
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
    args = parser.parse_args(argv)
    args.classical_engine = args.classical_engine or args.engine
    args.champion_engine = args.champion_engine or args.engine
    try:
        report = run_gate(args)
    except (OSError, UnicodeError, ValueError, KeyError) as error:
        print(f"strength gate failed: {error}", file=sys.stderr)
        return 2
    print(f"{report['decision']}: {args.output}")
    return 0 if report["decision"] == "promote" else 1


if __name__ == "__main__":
    raise SystemExit(main())
