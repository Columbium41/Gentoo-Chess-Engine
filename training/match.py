#!/usr/bin/env python3
"""Run a small reproducible UCI engine match and save PGNs plus metadata."""

import argparse
import json
import random
import sys
import time
from pathlib import Path


class TimeForfeit(Exception):
    """Raised when an engine exceeds the optional per-move wall-clock limit."""


def positive_integer(value):
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine-a", required=True, type=Path)
    parser.add_argument("--engine-b", required=True, type=Path)
    parser.add_argument("--games", type=positive_integer, default=2)
    parser.add_argument("--depth", type=positive_integer, default=3)
    parser.add_argument("--move-time-ms", type=positive_integer)
    parser.add_argument("--timeout-ms", type=positive_integer, default=30_000)
    parser.add_argument("--max-plies", type=positive_integer, default=512)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path,
                        default=Path("training/match-results.json"))
    parser.add_argument("--pgn", type=Path)
    return parser


def load_dependencies():
    if sys.version_info < (3, 11):
        raise SystemExit(
            "training/match.py requires Python 3.11+; "
            f"found {sys.version_info.major}.{sys.version_info.minor}")
    try:
        import chess
        import chess.engine
        import chess.pgn
    except ModuleNotFoundError as error:
        raise SystemExit(
            "training/match.py requires python-chess; "
            "install it with 'python3.11 -m pip install python-chess'") from error
    return chess, chess.engine, chess.pgn


def timeout_error(error):
    description = f"{type(error).__name__} {error}".lower()
    return "timeout" in description or "time limit" in description


def result_for_failed_color(chess, failed_color):
    if failed_color == chess.WHITE:
        return "0-1"
    if failed_color == chess.BLACK:
        return "1-0"
    return "1/2-1/2"


def run_game(chess, engine_module, pgn_module, engine_a, engine_b,
             game_number, white_is_a, args):
    white_path = engine_a if white_is_a else engine_b
    black_path = engine_b if white_is_a else engine_a
    game = pgn_module.Game()
    game.headers.update({
        "Event": "chess-engine Phase 4 match",
        "Site": "local",
        "Round": str(game_number),
        "White": "engine-a" if white_is_a else "engine-b",
        "Black": "engine-b" if white_is_a else "engine-a",
        "Seed": str(args.seed),
        "Depth": str(args.depth),
    })
    board = chess.Board()
    node = game
    white_engine = None
    black_engine = None
    failed_color = None
    failure = None
    active_color = None
    timeout_seconds = args.timeout_ms / 1000.0
    limit = engine_module.Limit(
        depth=args.depth,
        time=(args.move_time_ms / 1000.0
              if args.move_time_ms is not None else None),
    )

    try:
        active_color = chess.WHITE
        white_engine = engine_module.SimpleEngine.popen_uci(
            str(white_path), timeout=timeout_seconds)
        active_color = chess.BLACK
        black_engine = engine_module.SimpleEngine.popen_uci(
            str(black_path), timeout=timeout_seconds)
        for _ in range(args.max_plies):
            if board.outcome(claim_draw=True) is not None:
                break
            active_color = board.turn
            active_engine = white_engine if board.turn == chess.WHITE else black_engine
            move_started = time.monotonic()
            play_result = active_engine.play(board, limit)
            if (args.move_time_ms is not None and
                    time.monotonic() - move_started
                    > args.move_time_ms / 1000.0):
                raise TimeForfeit(
                    f"move exceeded {args.move_time_ms} ms wall-clock limit")
            move = play_result.move
            if move is None or move not in board.legal_moves:
                raise RuntimeError("engine returned no legal move")
            node = node.add_variation(move)
            board.push(move)
    except Exception as error:  # A match records failures instead of aborting.
        failed_color = active_color
        failure = error

    for engine in (black_engine, white_engine):
        if engine is not None:
            try:
                engine.quit()
            except Exception:
                pass

    if failure is not None:
        is_time_forfeit = isinstance(failure, TimeForfeit) or timeout_error(failure)
        result = result_for_failed_color(chess, failed_color)
        termination = "time forfeit" if is_time_forfeit else "engine crash"
        error_text = f"{type(failure).__name__}: {failure}"
        crash = not is_time_forfeit
    else:
        outcome = board.outcome(claim_draw=True)
        if outcome is None:
            result = "1/2-1/2"
            termination = "move limit"
        else:
            result = outcome.result()
            termination = outcome.termination.name.lower().replace("_", " ")
        is_time_forfeit = False
        error_text = ""
        crash = False

    game.headers["Result"] = result
    game.headers["Termination"] = termination
    pgn_text = game.accept(pgn_module.StringExporter(
        headers=True, variations=False, comments=False))
    return {
        "game": game_number,
        "seed": args.seed,
        "white": game.headers["White"],
        "black": game.headers["Black"],
        "result": result,
        "termination": termination,
        "plies": len(board.move_stack),
        "crash": crash,
        "time_forfeit": is_time_forfeit,
        "error": error_text,
        "pgn": pgn_text,
    }


def run_match(args):
    chess, engine_module, pgn_module = load_dependencies()
    for engine_path in (args.engine_a, args.engine_b):
        if not engine_path.is_file():
            raise SystemExit(f"engine is not a file: {engine_path}")

    color_assignments = [index % 2 == 0 for index in range(args.games)]
    random.Random(args.seed).shuffle(color_assignments)
    games = [
        run_game(chess, engine_module, pgn_module, args.engine_a,
                 args.engine_b, index + 1, white_is_a, args)
        for index, white_is_a in enumerate(color_assignments)
    ]
    summary = {
        "engine_a_wins": sum(
            game["result"] == ("1-0" if game["white"] == "engine-a" else "0-1")
            for game in games),
        "engine_b_wins": sum(
            game["result"] == ("1-0" if game["white"] == "engine-b" else "0-1")
            for game in games),
        "draws": sum(game["result"] == "1/2-1/2" for game in games),
        "crashes": sum(game["crash"] for game in games),
        "time_forfeits": sum(game["time_forfeit"] for game in games),
    }
    config = {
        "engine_a": str(args.engine_a),
        "engine_b": str(args.engine_b),
        "games": args.games,
        "depth": args.depth,
        "move_time_ms": args.move_time_ms,
        "timeout_ms": args.timeout_ms,
        "max_plies": args.max_plies,
        "seed": args.seed,
        "python": sys.version.split()[0],
        "python_chess": getattr(chess, "__version__", "unknown"),
    }
    payload = {"config": config, "summary": summary, "games": games}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n",
                           encoding="utf-8")
    pgn_path = args.pgn or args.output.with_suffix(".pgn")
    pgn_path.parent.mkdir(parents=True, exist_ok=True)
    pgn_path.write_text("\n\n".join(game["pgn"] for game in games) + "\n",
                        encoding="utf-8")
    print(f"match results: {args.output}")
    print(f"match PGNs: {pgn_path}")
    print(json.dumps(summary, sort_keys=True))


def main(argv=None):
    args = build_parser().parse_args(argv)
    run_match(args)


if __name__ == "__main__":
    main()
