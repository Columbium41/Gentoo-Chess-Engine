#!/usr/bin/env python3
"""SPSA tuning of the engine's search parameters (Fishtest-style).

Each iteration k draws a random sign vector delta (+1/-1 per parameter),
builds two engines with theta + c_k * delta and theta - c_k * delta, plays
``--pairs-per-iteration`` game pairs between them (each pair: one opening,
colours swapped) through ``training.match``, and moves theta by

    theta_i += a_k,i / c_k,i * (wins - losses) * delta_i

with wins and losses counted for the theta + c_k * delta engine. Gains follow
the Fishtest schedule for N = --iterations total iterations:

    c_k = c / (k + 1)^gamma,          c = c_end * N^gamma
    a_k = a / (A + k + 1)^alpha,      a = r_end * c_end^2 * (A + N)^alpha
    A = --a-ratio * N,  alpha = 0.602,  gamma = 0.101

so c_k reaches c_end and a_k / c_k^2 reaches r_end at the last iteration.
Engine values are rounded stochastically (so the expected value is the real
one) and clamped to [min, max]; theta is kept as a float, clamped too.

The engine must be a CHESS_SEARCH_TUNE build: its ``tuneparams`` command
prints the parameter list (name, value, min, max, c_end, r_end) as JSON,
which is also the --params file format. The state file (--state) is
rewritten after every iteration and a run resumes from it. ``--emit-cpp``
prints CHESS_SEARCH_PARAMS lines for include/search/search_params.hpp.
"""

from __future__ import annotations

import argparse
import copy
import json
import logging
import math
import os
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Callable

try:
    from training import match
except ModuleNotFoundError:  # ``python training/spsa.py``
    import match  # type: ignore[no-redef]

ALPHA = 0.602
GAMMA = 0.101
STATE_VERSION = 1
DEFAULT_OPENINGS = Path(__file__).resolve().parents[1] / "tools/search_ab_openings.epd"

# play(plus_values, minus_values, iteration) -> {"wins", "draws", "losses", ...}
# counted for the plus engine.
PlayFunction = Callable[[dict, dict, int], dict]


# ---------------------------------------------------------------- parameters

def validate_params(params) -> list[dict]:
    """Normalize and check a parameter list (engine ``tuneparams`` format)."""
    if isinstance(params, dict):
        params = params.get("params")
    if not isinstance(params, list) or not params:
        raise ValueError("expected a non-empty parameter list")
    result, names = [], set()
    for entry in params:
        try:
            spec = {"name": str(entry["name"]), "value": float(entry["value"]),
                    "min": int(entry["min"]), "max": int(entry["max"]),
                    "c_end": float(entry["c_end"]), "r_end": float(entry["r_end"])}
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"invalid parameter entry {entry!r}: {error}") from None
        if spec["name"] in names:
            raise ValueError(f"duplicate parameter {spec['name']}")
        if not spec["min"] <= spec["value"] <= spec["max"]:
            raise ValueError(f"{spec['name']}: value outside [min, max]")
        if not (spec["c_end"] > 0 and spec["r_end"] > 0):
            raise ValueError(f"{spec['name']}: c_end and r_end must be positive")
        names.add(spec["name"])
        result.append(spec)
    return result


def query_engine_params(engine: Path, timeout: float = 30.0) -> list[dict]:
    """Ask a tuning build for its parameters (``tuneparams``)."""
    completed = subprocess.run([str(engine)], input="tuneparams\nquit\n",
                               capture_output=True, text=True, timeout=timeout)
    for line in completed.stdout.splitlines():
        if line.startswith("{"):
            payload = json.loads(line)
            if not payload.get("tunable"):
                raise ValueError(f"{engine} is not a CHESS_SEARCH_TUNE build")
            return validate_params(payload)
    raise ValueError(f"{engine} did not answer tuneparams (not a tuning build?)")


def select_params(params: list[dict], only: str | None) -> list[dict]:
    if not only:
        return params
    wanted = [name.strip() for name in only.split(",") if name.strip()]
    by_name = {param["name"].lower(): param for param in params}
    missing = [name for name in wanted if name.lower() not in by_name]
    if missing:
        raise ValueError(f"unknown parameters: {', '.join(missing)}")
    return [by_name[name.lower()] for name in wanted]


# ---------------------------------------------------------------- SPSA math

def new_state(params: list[dict], iterations: int, *, seed: int = 0,
              a_ratio: float = 0.1, alpha: float = ALPHA, gamma: float = GAMMA,
              config: dict | None = None) -> dict:
    """A fresh SPSA state for ``iterations`` total iterations."""
    if iterations < 1:
        raise ValueError("iterations must be positive")
    big_a = a_ratio * iterations
    specs = []
    for param in validate_params(params):
        c = param["c_end"] * iterations ** gamma
        a_end = param["r_end"] * param["c_end"] ** 2
        specs.append({**param, "start": param["value"], "c": c,
                      "a": a_end * (big_a + iterations) ** alpha})
    return {
        "version": STATE_VERSION,
        "iterations": iterations,
        "A": big_a,
        "alpha": alpha,
        "gamma": gamma,
        "seed": seed,
        "params": [{key: spec[key] for key in
                    ("name", "start", "min", "max", "c_end", "r_end", "c", "a")}
                   for spec in specs],
        "theta": {spec["name"]: spec["value"] for spec in specs},
        "iteration": 0,
        "history": [],
        "config": config or {},
    }


def gains(state: dict, k: int) -> dict[str, tuple[float, float]]:
    """Per-parameter (a_k, c_k) at 0-based iteration k."""
    result = {}
    for spec in state["params"]:
        a_k = spec["a"] / (state["A"] + k + 1) ** state["alpha"]
        c_k = spec["c"] / (k + 1) ** state["gamma"]
        result[spec["name"]] = (a_k, c_k)
    return result


def clamp(value: float, low: float, high: float) -> float:
    return min(max(value, low), high)


def round_value(value: float, low: int, high: int, rng: random.Random) -> int:
    """Stochastic rounding (expected value preserved), then clamping."""
    value = clamp(value, low, high)
    floor = math.floor(value)
    rounded = floor + (1 if rng.random() < value - floor else 0)
    return int(clamp(rounded, low, high))


def iteration_rng(state: dict, k: int) -> random.Random:
    # Derived from (seed, k) only, so a resumed run draws the same deltas.
    return random.Random(f"spsa:{state['seed']}:{k}")


def perturbation(state: dict, k: int) -> dict:
    """Signs and the integer engine values of iteration k."""
    rng = iteration_rng(state, k)
    gain = gains(state, k)
    delta, plus, minus = {}, {}, {}
    for spec in state["params"]:
        name = spec["name"]
        delta[name] = rng.choice((-1, 1))
    for spec in state["params"]:
        name = spec["name"]
        step = gain[name][1] * delta[name]
        theta = state["theta"][name]
        plus[name] = round_value(theta + step, spec["min"], spec["max"], rng)
        minus[name] = round_value(theta - step, spec["min"], spec["max"], rng)
    return {"delta": delta, "plus": plus, "minus": minus, "gains": gain}


def apply_result(state: dict, k: int, delta: dict, result: float) -> dict:
    """theta += a_k / c_k * result * delta (clamped); returns the new theta."""
    gain = gains(state, k)
    theta = dict(state["theta"])
    for spec in state["params"]:
        name = spec["name"]
        a_k, c_k = gain[name]
        theta[name] = clamp(theta[name] + a_k / c_k * result * delta[name],
                            spec["min"], spec["max"])
    return theta


def step(state: dict, play: PlayFunction) -> dict:
    """Runs one iteration in place and returns its history record."""
    k = state["iteration"]
    if k >= state["iterations"]:
        raise ValueError("all iterations are done")
    drawn = perturbation(state, k)
    started = time.monotonic()
    outcome = play(drawn["plus"], drawn["minus"], k)
    wins, draws, losses = (int(outcome[key]) for key in ("wins", "draws", "losses"))
    state["theta"] = apply_result(state, k, drawn["delta"], wins - losses)
    record = {
        "iteration": k + 1,
        "wins": wins, "draws": draws, "losses": losses,
        "delta": drawn["delta"], "plus": drawn["plus"], "minus": drawn["minus"],
        "c_k": {name: value[1] for name, value in drawn["gains"].items()},
        "theta": dict(state["theta"]),
        "seconds": round(time.monotonic() - started, 3),
    }
    for key in ("crashes", "time_forfeits", "illegal_moves", "evaluator_fallbacks"):
        if outcome.get(key):
            record[key] = outcome[key]
    state["history"].append(record)
    state["iteration"] = k + 1
    return record


def rounded_theta(state: dict) -> dict[str, int]:
    return {spec["name"]: int(round(clamp(state["theta"][spec["name"]],
                                          spec["min"], spec["max"])))
            for spec in state["params"]}


def write_json(path: Path, payload: dict) -> None:
    """Atomic write (a crash never leaves a truncated state)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with open(fd, "w", encoding="utf-8", closefd=True) as stream:
            json.dump(payload, stream, indent=1, sort_keys=True)
            stream.write("\n")
        os.replace(name, path)
    except BaseException:
        Path(name).unlink(missing_ok=True)
        raise


def load_state(path: Path) -> dict:
    state = json.loads(path.read_text(encoding="utf-8"))
    if state.get("version") != STATE_VERSION:
        raise ValueError(f"unsupported SPSA state version in {path}")
    return state


def run(state: dict, play: PlayFunction, *, state_path: Path | None = None,
        log=print) -> dict:
    """Runs the remaining iterations, checkpointing after each."""
    while state["iteration"] < state["iterations"]:
        record = step(state, play)
        if state_path is not None:
            write_json(state_path, state)
        theta = " ".join(f"{name}={value:.2f}" for name, value in record["theta"].items())
        log(f"iteration {record['iteration']}/{state['iterations']} "
            f"+{record['wins']} ={record['draws']} -{record['losses']} "
            f"({record['seconds']:.1f}s) theta {theta}", flush=True)
    return state


def final_output(state: dict) -> dict:
    return {
        "iterations": state["iteration"],
        "values": rounded_theta(state),
        "theta": dict(state["theta"]),
        "start": {spec["name"]: spec["start"] for spec in state["params"]},
        "params": [{"name": spec["name"], "value": rounded_theta(state)[spec["name"]],
                    "min": spec["min"], "max": spec["max"],
                    "c_end": spec["c_end"], "r_end": spec["r_end"]}
                   for spec in state["params"]],
    }


def emit_cpp(payload: dict) -> str:
    """CHESS_SEARCH_PARAMS lines (search_params.hpp) for tuned values.

    Accepts a state file, an --output file, or a parameter list.
    """
    if "theta" in payload and "history" in payload:
        payload = final_output(payload)
    params = payload["params"] if isinstance(payload, dict) else payload
    start = payload.get("start", {}) if isinstance(payload, dict) else {}
    lines = []
    for spec in params:
        value = int(round(float(spec["value"])))
        line = (f"    X({spec['name'] + ',':<22} {value:>5}, {spec['min']:>4}, "
                f"{spec['max']:>4}, {spec['c_end']:>4g}, {spec['r_end']:g})")
        was = start.get(spec["name"])
        if was is not None and int(round(was)) != value:
            line += f"  /* was {int(round(was))} */"
        lines.append(line + " \\")
    if lines:
        lines[-1] = lines[-1][:-2]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- matches

def match_player(args) -> PlayFunction:
    """A play function that runs training.match games between theta+ and theta-."""
    chess, engine_module, pgn_module = match.load_dependencies()
    try:
        fens = match.load_opening_fens(args.openings)
    except (OSError, UnicodeError, ValueError) as error:
        raise SystemExit(f"cannot read openings: {args.openings}: {error}") from error
    tc = f"{args.tc[0]:g}+{args.tc[1]:g}"
    argv = ["--engine-a", str(args.engine), "--engine-b", str(args.engine),
            "--tc", tc, "--depth", str(args.depth), "--timeout-ms", str(args.timeout_ms),
            "--max-plies", str(args.max_plies), "--threads", str(args.threads),
            "--seed", str(args.seed)]
    if args.nnue_file is not None:
        argv += ["--nnue-file", str(args.nnue_file)]
    if args.nnue_manifest is not None:
        argv += ["--nnue-manifest", str(args.nnue_manifest)]
    match_args = match.build_parser().parse_args(argv)
    # Same candidate checks as training.match (manifest hash, layout).
    match.candidate_metadata(args.nnue_file, args.nnue_manifest)
    extra = list(args.option or [])
    pairs = args.pairs_per_iteration

    def play(plus: dict, minus: dict, k: int) -> dict:
        iteration_args = copy.copy(match_args)
        iteration_args.seed = args.seed * 1_000_003 + k
        iteration_args.engine_a_option = extra + list(plus.items())
        iteration_args.engine_b_option = extra + list(minus.items())
        schedule = match.select_paired_schedule(fens, 2 * pairs, iteration_args.seed)

        def play_one(index, opening_fen, white_is_a, registry):
            return match.run_game(chess, engine_module, pgn_module, args.engine, args.engine,
                                  index + 1, white_is_a, iteration_args, opening_fen,
                                  registry=registry)

        games = match.play_schedule(schedule, play_one, args.concurrency, lambda _games: False)
        scores = [match.game_score_for_a(game) for game in games]
        failures = [game for game in games if game["crash"] or game["illegal_move"]
                    or game["evaluator_fallback"]]
        for game in failures:
            print(f"warning: iteration {k + 1} game {game['game']}: {game['termination']}: "
                  f"{game['error']}", file=sys.stderr)
        return {
            "wins": scores.count(1.0), "draws": scores.count(0.5), "losses": scores.count(0.0),
            "crashes": sum(game["crash"] for game in games),
            "time_forfeits": sum(game["time_forfeit"] for game in games),
            "illegal_moves": sum(game["illegal_move"] for game in games),
            "evaluator_fallbacks": sum(game["evaluator_fallback"] for game in games),
        }

    return play


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--engine", type=Path, help="CHESS_SEARCH_TUNE engine binary")
    parser.add_argument("--params", type=Path,
                        help="parameter JSON (tuneparams output); default: ask the engine")
    parser.add_argument("--only", help="comma-separated subset of parameters to tune")
    parser.add_argument("--iterations", type=match.positive_integer, default=100)
    parser.add_argument("--pairs-per-iteration", type=match.positive_integer, default=4)
    parser.add_argument("--tc", type=match.time_control, default=(8.0, 0.08), metavar="BASE+INC")
    parser.add_argument("--depth", type=match.positive_integer, default=64,
                        help="depth cap per move on top of the clock (as training.match)")
    parser.add_argument("--concurrency", type=match.positive_integer, default=1,
                        help="games at once; keep within the performance cores")
    parser.add_argument("--threads", type=match.positive_integer, default=1)
    parser.add_argument("--openings", type=Path, default=DEFAULT_OPENINGS)
    parser.add_argument("--nnue-file", type=Path,
                        help="network for both engines (without it both play classical)")
    parser.add_argument("--nnue-manifest", type=Path)
    parser.add_argument("--option", type=match.uci_option, action="append",
                        help="extra NAME=VALUE UCI option for both engines")
    parser.add_argument("--timeout-ms", type=match.positive_integer, default=30_000)
    parser.add_argument("--max-plies", type=match.positive_integer, default=512)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--a-ratio", type=float, default=0.1, help="A = ratio * iterations")
    parser.add_argument("--state", type=Path, help="resumable checkpoint, rewritten each iteration")
    parser.add_argument("--output", type=Path, help="final tuned values (JSON)")
    parser.add_argument("--emit-cpp", type=Path, metavar="JSON",
                        help="print CHESS_SEARCH_PARAMS lines from a state/output file and exit")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.emit_cpp is not None:
        sys.stdout.write(emit_cpp(json.loads(args.emit_cpp.read_text(encoding="utf-8"))))
        return 0
    # python-chess warns about every non-standard info line at startup.
    logging.getLogger("chess.engine").setLevel(logging.ERROR)
    if args.engine is None or not args.engine.is_file():
        raise SystemExit("--engine must name the tuning engine binary")
    if args.state is not None and args.state.exists():
        state = load_state(args.state)
        print(f"resuming {args.state} at iteration {state['iteration']}/{state['iterations']}")
    else:
        try:
            params = (validate_params(json.loads(args.params.read_text(encoding="utf-8")))
                      if args.params else query_engine_params(args.engine))
            params = select_params(params, args.only)
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            raise SystemExit(f"cannot load parameters: {error}") from error
        config = {"engine": str(args.engine), "tc": f"{args.tc[0]:g}+{args.tc[1]:g}",
                  "pairs_per_iteration": args.pairs_per_iteration,
                  "openings": str(args.openings),
                  "nnue_file": str(args.nnue_file) if args.nnue_file else None}
        state = new_state(params, args.iterations, seed=args.seed, a_ratio=args.a_ratio,
                          config=config)
        if args.state is not None:
            write_json(args.state, state)
    run(state, match_player(args), state_path=args.state)
    output = final_output(state)
    print(json.dumps(output["values"], sort_keys=True))
    if args.output is not None:
        write_json(args.output, output)
        print(f"spsa output: {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
