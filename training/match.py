#!/usr/bin/env python3
"""Run a small reproducible UCI engine match and save PGNs plus metadata."""

import argparse
import hashlib
import json
import math
import platform
import random
import sys
import time
from pathlib import Path

try:
    from training.nnue.network_manifest import verify_network_manifest
except ModuleNotFoundError:
    # Support the documented ``python training/match.py`` invocation.
    from nnue.network_manifest import verify_network_manifest


class TimeForfeit(Exception):
    """Raised when an engine exceeds the optional per-move wall-clock limit."""


class IllegalMove(Exception):
    """Raised when an engine reports a move that cannot be played."""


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
    parser.add_argument("--openings", type=Path)
    parser.add_argument("--paired-openings", action="store_true")
    parser.add_argument("--opponent-elo", type=int)
    parser.add_argument("--own-book", choices=("true", "false"))
    parser.add_argument("--book-file", type=Path)
    parser.add_argument("--nnue-file", type=Path)
    parser.add_argument("--nnue-manifest", type=Path)
    for side in ("a", "b"):
        parser.add_argument(f"--engine-{side}-nnue-file", type=Path)
        parser.add_argument(f"--engine-{side}-nnue-manifest", type=Path)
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


def load_opening_fens(path: Path) -> list[str]:
    """Return validated FENs from an opening fixture."""
    lines = path.read_text(encoding="utf-8").splitlines()
    try:
        import chess
    except ModuleNotFoundError as error:
        raise ValueError("validating openings requires python-chess") from error
    fens = []
    for line_number, line in enumerate(lines, 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        fen = line.split(";", 1)[0].strip()
        try:
            chess.Board(fen)
        except ValueError as error:
            raise ValueError(f"invalid FEN on line {line_number}: {fen}") from error
        fens.append(fen)
    if not fens:
        raise ValueError(f"opening file contains no FENs: {path}")
    return fens


def score_to_elo(score: float, games: int) -> float:
    if games < 1 or not 0 <= score <= 1:
        raise ValueError("score must be between 0 and 1 and games must be positive")
    p = (score * games + 0.5) / (games + 1) if score in (0, 1) else score
    return 400 * math.log10(p / (1 - p))


def elo_interval(score: float, games: int) -> tuple[float, float]:
    if games < 1 or not 0 <= score <= 1:
        raise ValueError("score must be between 0 and 1 and games must be positive")
    p = (score * games + 0.5) / (games + 1) if score in (0, 1) else score
    margin = 1.96 * math.sqrt(p * (1 - p) / games)
    low, high = max(1e-9, p - margin), min(1 - 1e-9, p + margin)
    return (score_to_elo(low, 1), score_to_elo(high, 1))


def select_openings(fens, games, seed):
    chooser = random.Random(seed)
    return [chooser.choice(fens) for _ in range(games)]


def select_paired_schedule(fens, games, seed):
    if games % 2:
        raise ValueError("paired openings require an even game count")
    chooser = random.Random(seed)
    schedule = []
    for _ in range(games // 2):
        fen = chooser.choice(fens)
        schedule.extend(((fen, True), (fen, False)))
    return schedule


def select_color_assignments(games, seed):
    assignments = [index % 2 == 0 for index in range(games)]
    random.Random(seed).shuffle(assignments)
    return assignments


def configure_engine(engine, args, side=None):
    options = {}
    if args.own_book is not None:
        options["OwnBook"] = args.own_book == "true"
    if args.book_file is not None:
        options["BookFile"] = str(args.book_file)
    network = (getattr(args, f"engine_{side}_nnue_file") or args.nnue_file
               if side else args.nnue_file)
    if network is not None:
        options["NNUEFile"] = str(network.resolve())
    if options:
        engine.configure(options)


def engine_identity(engine, path):
    """Return JSON-safe UCI identity data, with truthful fallbacks."""
    reported = {}
    try:
        candidate = getattr(engine, "id", {})
        if isinstance(candidate, dict):
            reported = candidate
    except Exception:
        pass
    return {
        "name": str(reported.get("name", "unknown")),
        "version": str(reported.get("version", "unknown")),
        "author": str(reported["author"]) if "author" in reported else "unknown",
        "path": str(path),
    }


def candidate_metadata(network_path, manifest_path):
    if network_path is None:
        if manifest_path is not None:
            raise SystemExit("NNUE manifest requires a network file")
        return {"name": "classical"}
    manifest_path = manifest_path or network_path.with_suffix(".manifest.json")
    try:
        manifest = verify_network_manifest(network_path, manifest_path)
    except (OSError, UnicodeError, ValueError) as error:
        raise SystemExit(f"invalid NNUE candidate: {error}") from error
    return {
        "name": "nnue",
        "nnue": str(network_path.resolve()),
        "network_sha256": manifest["network"]["sha256"],
        "manifest_path": str(manifest_path.resolve()),
        "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
        "output_scale": manifest["output_scale"],
        "feature_layout_id": manifest["feature_layout_id"],
    }


def run_game(chess, engine_module, pgn_module, engine_a, engine_b,
             game_number, white_is_a, args, opening_fen=None):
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
        "OpeningFEN": opening_fen or "startpos",
    })
    if opening_fen:
        game.headers.update({"SetUp": "1", "FEN": opening_fen})
    board = chess.Board(opening_fen) if opening_fen else chess.Board()
    node = game
    white_engine = None
    black_engine = None
    identities = {"engine_a": {"name": "unknown", "version": "unknown", "author": "unknown", "path": str(engine_a)},
                  "engine_b": {"name": "unknown", "version": "unknown", "author": "unknown", "path": str(engine_b)}}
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
        identities["engine_a" if white_is_a else "engine_b"] = engine_identity(white_engine, white_path)
        configure_engine(white_engine, args, "a" if white_is_a else "b")
        active_color = chess.BLACK
        black_engine = engine_module.SimpleEngine.popen_uci(
            str(black_path), timeout=timeout_seconds)
        identities["engine_b" if white_is_a else "engine_a"] = engine_identity(black_engine, black_path)
        configure_engine(black_engine, args, "b" if white_is_a else "a")
        for _ in range(args.max_plies):
            if board.outcome(claim_draw=True) is not None:
                break
            active_color = board.turn
            active_engine = white_engine if board.turn == chess.WHITE else black_engine
            move_started = time.monotonic()
            play_result = active_engine.play(board, limit)
            if time.monotonic() - move_started > timeout_seconds:
                raise TimeForfeit(
                    f"move exceeded {args.timeout_ms} ms wall-clock limit")
            move = play_result.move
            if move is None or move not in board.legal_moves:
                raise IllegalMove("engine returned no legal move")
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
        illegal_move = (isinstance(failure, IllegalMove) or
                        "illegal move" in str(failure).lower())
        termination = ("time forfeit" if is_time_forfeit else
                       "illegal move" if illegal_move else "engine crash")
        error_text = f"{type(failure).__name__}: {failure}"
        crash = not is_time_forfeit and not illegal_move
    else:
        outcome = board.outcome(claim_draw=True)
        if outcome is None:
            result = "1/2-1/2"
            termination = "move limit"
        else:
            result = outcome.result()
            termination = outcome.termination.name.lower().replace("_", " ")
        is_time_forfeit = False
        illegal_move = False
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
        "illegal_move": illegal_move,
        "error": error_text,
        "pgn": pgn_text,
        "OpeningFEN": opening_fen or "startpos",
        "engine_identities": identities,
    }


def run_match(args):
    chess, engine_module, pgn_module = load_dependencies()
    for engine_path in (args.engine_a, args.engine_b):
        if not engine_path.is_file():
            raise SystemExit(f"engine is not a file: {engine_path}")

    if args.nnue_file and (args.engine_a_nnue_file or args.engine_b_nnue_file):
        raise SystemExit("--nnue-file cannot be combined with per-engine NNUE files")
    evaluators = {}
    for side in ("a", "b"):
        network = getattr(args, f"engine_{side}_nnue_file") or args.nnue_file
        manifest_path = (getattr(args, f"engine_{side}_nnue_manifest")
                         or args.nnue_manifest)
        evaluators[f"engine_{side}"] = candidate_metadata(network, manifest_path)

    try:
        openings = load_opening_fens(args.openings) if args.openings else None
    except (OSError, UnicodeError, ValueError) as error:
        raise SystemExit(f"cannot read openings: {args.openings}: {error}") from error
    if args.paired_openings:
        if not openings:
            raise SystemExit("--paired-openings requires --openings")
        try:
            schedule = select_paired_schedule(openings, args.games, args.seed)
        except ValueError as error:
            raise SystemExit(str(error)) from error
    else:
        selected_openings = select_openings(openings, args.games, args.seed) if openings else [None] * args.games
        schedule = list(zip(selected_openings, select_color_assignments(args.games, args.seed)))
    games = [
        run_game(chess, engine_module, pgn_module, args.engine_a,
                 args.engine_b, index + 1, white_is_a, args, opening_fen)
        for index, (opening_fen, white_is_a) in enumerate(schedule)
    ]
    summary = {
        "results": [game["result"] for game in games],
        "engine_a_wins": sum(
            game["result"] == ("1-0" if game["white"] == "engine-a" else "0-1")
            for game in games),
        "engine_b_wins": sum(
            game["result"] == ("1-0" if game["white"] == "engine-b" else "0-1")
            for game in games),
        "draws": sum(game["result"] == "1/2-1/2" for game in games),
        "crashes": sum(game["crash"] for game in games),
        "time_forfeits": sum(game["time_forfeit"] for game in games),
        "illegal_moves": sum(game["illegal_move"] for game in games),
    }
    score = (summary["engine_a_wins"] + 0.5 * summary["draws"]) / args.games
    summary.update({"raw_score": score, "corrected_score":
                    (score * args.games + 0.5) / (args.games + 1)
                    if score in (0, 1) else score,
                    "relative_elo": score_to_elo(score, args.games),
                    "relative_elo_interval": elo_interval(score, args.games)})
    if args.opponent_elo is not None:
        summary["absolute_elo_estimate"] = args.opponent_elo + summary["relative_elo"]
    identities = {}
    for side, path in (("engine_a", args.engine_a), ("engine_b", args.engine_b)):
        identities[side] = next(
            (game["engine_identities"][side] for game in games
             if game["engine_identities"][side]["name"] != "unknown"),
            {"name": "unknown", "version": "unknown", "author": "unknown", "path": str(path)},
        )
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
        "openings": str(args.openings) if args.openings else None,
        "paired_openings": args.paired_openings,
        "opponent_elo": args.opponent_elo,
        "own_book": args.own_book,
        "book_file": str(args.book_file) if args.book_file else None,
        "engine_a_identity": identities["engine_a"],
        "engine_b_identity": identities["engine_b"],
        "hardware": {
            "system": platform.system(), "release": platform.release(),
            "machine": platform.machine(), "processor": platform.processor(),
        },
        "resource_limits": {
            "depth": args.depth, "move_time_ms": args.move_time_ms,
            "timeout_ms": args.timeout_ms, "max_plies": args.max_plies,
        },
        "evaluator": (evaluators["engine_a"] if evaluators["engine_a"]["name"] == "nnue" else
                      {"name": "classical", "nnue": "unimplemented"}),
        "evaluators": evaluators,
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
    return payload


def main(argv=None):
    args = build_parser().parse_args(argv)
    run_match(args)


if __name__ == "__main__":
    main()
