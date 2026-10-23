#!/usr/bin/env python3
"""Run a small reproducible UCI engine match and save PGNs plus metadata."""

import argparse
import concurrent.futures
import hashlib
import json
import math
import platform
import random
import sys
import tempfile
import threading
import time
from pathlib import Path

try:
    from training.nnue.network_manifest import verify_network_manifest
    from training.artifacts import publish_artifacts, validate_artifact_paths
    from training.uci_activation import (
        EvaluatorFallbackError, check_info_for_fallback, classical_option,
        verify_engine_activation, verify_no_runtime_fallback)
    from training.run_record import build_run_record
except ModuleNotFoundError:
    # Support the documented ``python training/match.py`` invocation.
    from nnue.network_manifest import verify_network_manifest
    from artifacts import publish_artifacts, validate_artifact_paths
    from uci_activation import (
        EvaluatorFallbackError, check_info_for_fallback, classical_option,
        verify_engine_activation, verify_no_runtime_fallback)
    from run_record import build_run_record


class TimeForfeit(Exception):
    """Raised when an engine exceeds the optional per-move wall-clock limit."""


class IllegalMove(Exception):
    """Raised when an engine reports a move that cannot be played."""


class GameCancelled(Exception):
    """Raised in a game whose result is no longer needed (SPRT stop or interrupt)."""


def _kill_engine(engine):
    # Killing a python-chess engine's process fails its pending search in the
    # game thread, and its background loop then closes itself.
    stop = (getattr(getattr(engine, "transport", None), "kill", None)
            or getattr(engine, "close", None) or getattr(engine, "quit", None))
    try:
        if stop is not None:
            stop()
    except Exception:
        pass


class EngineRegistry:
    """Engine processes of in-flight games, so a stop or interrupt can kill them all."""

    def __init__(self):
        self._lock = threading.Lock()
        self._engines = []
        self.cancelled = False

    def add(self, engine):
        with self._lock:
            if not self.cancelled:
                self._engines.append(engine)
                return
        _kill_engine(engine)
        raise GameCancelled("game cancelled before it started")

    def discard(self, engine):
        with self._lock:
            if engine in self._engines:
                self._engines.remove(engine)

    def kill_all(self):
        with self._lock:
            self.cancelled = True
            engines, self._engines = self._engines, []
        for engine in engines:
            _kill_engine(engine)


def positive_integer(value):
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def time_control(value):
    """Parse BASE+INC seconds, for example ``8+0.08``."""
    try:
        base_text, _, inc_text = value.partition("+")
        base, inc = float(base_text), float(inc_text or 0)
    except ValueError:
        raise argparse.ArgumentTypeError("expected BASE+INC seconds") from None
    if not (base > 0 and inc >= 0) or base != base or inc != inc:
        raise argparse.ArgumentTypeError("BASE must be positive and INC non-negative")
    return base, inc


def uci_option(value):
    """Parse NAME=VALUE for an extra UCI option."""
    name, sep, option_value = value.partition("=")
    if not sep or not name.strip():
        raise argparse.ArgumentTypeError("expected NAME=VALUE")
    return name.strip(), option_value


def sprt_bounds(value):
    try:
        low, high = (float(part) for part in value.split(","))
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected ELO0,ELO1 (for example 0,5), got {value!r}")
    if not (math.isfinite(low) and math.isfinite(high)) or low >= high:
        raise argparse.ArgumentTypeError(f"SPRT bounds need finite ELO0 < ELO1, got {value!r}")
    return low, high


def open_probability(value):
    number = float(value)
    if not 0 < number < 1:
        raise argparse.ArgumentTypeError(f"expected a value strictly between 0 and 1, got {value!r}")
    return number


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine-a", required=True, type=Path)
    parser.add_argument("--engine-b", required=True, type=Path)
    parser.add_argument("--games", type=positive_integer, default=2)
    parser.add_argument("--depth", type=positive_integer, default=3)
    timing = parser.add_mutually_exclusive_group()
    timing.add_argument("--move-time-ms", type=positive_integer)
    timing.add_argument("--tc", type=time_control, metavar="BASE+INC",
                        help="per-game clock in seconds, e.g. 8+0.08")
    parser.add_argument("--timeout-ms", type=positive_integer, default=30_000)
    parser.add_argument("--max-plies", type=positive_integer, default=512)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=positive_integer, default=1)
    parser.add_argument("--concurrency", type=positive_integer, default=1, metavar="N",
                        help="games played at once, each with its own engine pair "
                             "(default 1). Game i keeps the opening, colours and seed it "
                             "has at N=1, results are recorded in game order, and SPRT "
                             "stops on the same game-ordered prefix. Only the side to "
                             "move searches, so N * --threads should not exceed the "
                             "performance cores (N = 3-4 on an M1, whose efficiency cores "
                             "are much slower): oversubscription slows engines and "
                             "distorts --tc and --move-time-ms results")
    parser.add_argument("--output", type=Path,
                        default=Path("training/match-results.json"))
    parser.add_argument("--pgn", type=Path)
    parser.add_argument("--openings", type=Path)
    parser.add_argument("--paired-openings", action="store_true")
    parser.add_argument("--sprt", type=sprt_bounds, metavar="ELO0,ELO1",
                        help="stop early by SPRT between these logistic Elo bounds; "
                             "--games is the cap")
    parser.add_argument("--sprt-alpha", type=open_probability, default=0.05)
    parser.add_argument("--sprt-beta", type=open_probability, default=0.05)
    parser.add_argument("--opponent-elo", type=int)
    parser.add_argument("--own-book", choices=("true", "false"))
    parser.add_argument("--book-file", type=Path)
    parser.add_argument("--nnue-file", type=Path)
    parser.add_argument("--nnue-manifest", type=Path)
    for side in ("a", "b"):
        parser.add_argument(f"--engine-{side}-nnue-file", type=Path)
        parser.add_argument(f"--engine-{side}-nnue-manifest", type=Path)
        parser.add_argument(f"--engine-{side}-threads", type=positive_integer)
        parser.add_argument(f"--engine-{side}-option", type=uci_option, action="append",
                            default=[], metavar="NAME=VALUE",
                            help="extra UCI option for this engine; repeatable")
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
            board = chess.Board(fen)
            if not board.is_valid():
                raise ValueError("invalid board")
        except ValueError as error:
            raise ValueError(f"invalid position on line {line_number}: {fen}: {error}") from error
        fens.append(board.fen())
    if not fens:
        raise ValueError(f"opening file contains no FENs: {path}")
    return fens


def score_to_elo(score: float, games: int) -> float:
    if games < 1 or not 0 <= score <= 1:
        raise ValueError("score must be between 0 and 1 and games must be positive")
    p = (score * games + 0.5) / (games + 1) if score in (0, 1) else score
    return 400 * math.log10(p / (1 - p))


def paired_score_to_elo(score: float, independent_clusters: int) -> float:
    """Convert a paired cluster score using a continuous add-half correction."""
    if independent_clusters < 1 or not 0 <= score <= 1:
        raise ValueError("score must be between 0 and 1 and clusters must be positive")
    p = (score * independent_clusters + 0.5) / (independent_clusters + 1)
    return 400 * math.log10(p / (1 - p))


def elo_interval(score: float, games: int) -> tuple[float, float]:
    if games < 1 or not 0 <= score <= 1:
        raise ValueError("score must be between 0 and 1 and games must be positive")
    p = (score * games + 0.5) / (games + 1) if score in (0, 1) else score
    margin = 1.96 * math.sqrt(p * (1 - p) / games)
    low, high = max(1e-9, p - margin), min(1 - 1e-9, p + margin)
    return (score_to_elo(low, 1), score_to_elo(high, 1))


def logistic_score(elo):
    return 1.0 / (1.0 + 10.0 ** (-elo / 400.0))


def _mle_distribution(pdf, values, mean):
    """Distribution closest to ``pdf`` in KL(pdf || p) with the given mean.

    The solution has the form p_i = pdf_i / (1 + theta * (a_i - mean)); theta is
    the root of sum_i p_i * (a_i - mean) = 0, which is monotone, so bisect on
    the interval that keeps every denominator positive.
    """
    deviations = [value - mean for value in values]
    low = -1.0 / max(deviations)
    high = -1.0 / min(deviations)

    def drift(theta):
        return sum(q * d / (1.0 + theta * d) for q, d in zip(pdf, deviations))

    eps = 1e-12 * (high - low)
    low, high = low + eps, high - eps
    for _ in range(200):
        mid = 0.5 * (low + high)
        if drift(mid) > 0:  # drift decreases in theta
            low = mid
        else:
            high = mid
    theta = 0.5 * (low + high)
    return [q / (1.0 + theta * d) for q, d in zip(pdf, deviations)]


def sprt_llr(counts, elo0, elo1):
    """Generalized SPRT log-likelihood ratio of H1 (elo1) against H0 (elo0).

    ``counts`` are outcome frequencies for scores 0, 1/k, ..., 1 (k = len - 1):
    3 entries for trinomial W/D/L games (score 0, 0.5, 1) or 5 entries for
    pentanomial game-pair means (0, 0.25, 0.5, 0.75, 1). Elo is logistic.
    Following fishtest (stat_util.LLR / LLR_logistic, official-stockfish/
    fishtest) and Michel Van den Bergh's GSPRT note
    (https://hardy.uhasselt.be/Toga/GSPRT_approximation.pdf):

        LLR = N * sum_i pdf_i * (ln p1_i - ln p0_i)

    where pdf is the empirical distribution and p_j is its maximum-likelihood
    (minimum KL) re-weighting with mean logistic(elo_j). Zero counts are
    regularized to 1e-3 as fishtest does, so the MLE always exists.
    """
    n = sum(counts)
    if n <= 0:
        return 0.0
    values = [i / (len(counts) - 1) for i in range(len(counts))]
    weights = [c if c > 0 else 1e-3 for c in counts]
    total = sum(weights)
    pdf = [w / total for w in weights]
    p0 = _mle_distribution(pdf, values, logistic_score(elo0))
    p1 = _mle_distribution(pdf, values, logistic_score(elo1))
    return n * sum(q * (math.log(b) - math.log(a)) for q, a, b in zip(pdf, p0, p1))


def sprt_decision(llr, alpha, beta):
    """Wald bounds A = ln(beta/(1-alpha)), B = ln((1-beta)/alpha)."""
    lower, upper = math.log(beta / (1 - alpha)), math.log((1 - beta) / alpha)
    outcome = "H1" if llr >= upper else "H0" if llr <= lower else "inconclusive"
    return lower, upper, outcome


def game_score_for_a(game):
    """Engine A's score in one game: 0, 0.5 or 1."""
    if game["result"] == "1/2-1/2":
        return 0.5
    return 1.0 if game["result"] == ("1-0" if game["white"] == "engine-a" else "0-1") else 0.0


def sprt_counts(games, paired):
    if paired:
        counts = [0] * 5
        for first, second in zip(games[::2], games[1::2]):
            counts[round(2 * (game_score_for_a(first) + game_score_for_a(second)))] += 1
    else:
        counts = [0] * 3
        for game in games:
            counts[round(2 * game_score_for_a(game))] += 1
    return counts


def select_openings(fens, games, seed):
    chooser = random.Random(seed)
    return [chooser.choice(fens) for _ in range(games)]


def select_paired_schedule(fens, games, seed):
    if games % 2:
        raise ValueError("paired openings require an even game count")
    chooser = random.Random(seed)
    schedule = []
    pool = []
    previous = None
    for _ in range(games // 2):
        if not pool:
            pool = list(fens)
            chooser.shuffle(pool)
            if len(pool) > 1 and pool[-1] == previous:
                pool[0], pool[-1] = pool[-1], pool[0]
        fen = pool.pop()
        previous = fen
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
    else:
        options.update(classical_option(engine))
    effective_threads = (getattr(args, f"engine_{side}_threads", None) or args.threads
                        if side else args.threads)
    if effective_threads != 1:
        options["Threads"] = effective_threads
    if side:
        options.update(getattr(args, f"engine_{side}_option", None) or [])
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
        "raw_score_units": "integer_runtime_score",
        "score_contract": "nnue-v1; uci_cp_conversion=none",
    }


def paired_opening_statistics(games):
    import chess

    def cluster_key(fen):
        board = chess.Board(fen)
        if not board.is_valid():
            raise ValueError("paired opening statistics require valid positions")
        # The fullmove number is display metadata; the first five canonical
        # FEN fields capture the board and rule-relevant halfmove clock.
        return " ".join(board.fen().split()[:5])

    clusters = {}
    if len(games) % 2:
        raise ValueError("paired opening statistics need an even number of games")
    pair_count = 0
    for index in range(0, len(games), 2):
        first, second = games[index:index + 2]
        opening = cluster_key(first["OpeningFEN"])
        if opening != cluster_key(second["OpeningFEN"]) or first["white"] == second["white"]:
            raise ValueError("paired games must share an opening and swap candidate colors")
        pair_scores = []
        for game in (first, second):
            result_for_a = "1-0" if game["white"] == "engine-a" else "0-1"
            pair_scores.append(1.0 if game["result"] == result_for_a else
                               0.5 if game["result"] == "1/2-1/2" else 0.0)
        clusters.setdefault(opening, []).append(sum(pair_scores) / 2)
        pair_count += 1
    means = [sum(scores) / len(scores) for scores in clusters.values()]
    average = sum(means) / len(means) if means else 0.0
    margin = math.sqrt(math.log(40) / (2 * len(means))) if means else 1.0
    interval = [max(0.0, average - margin), min(1.0, average + margin)]
    return {
        "pair_count": pair_count,
        "unique_opening_pairs": len(clusters),
        "repeated_opening_pairs": sum(max(0, len(scores) - 1) for scores in clusters.values()),
        "opening_cluster_candidate_score": average,
        "cluster_score_95_interval": interval,
        "uncertainty_unit": "unique_opening_cluster",
        "independent_cluster_count": len(clusters),
        "interval_method": "95% Hoeffding bound; assumes independent opening clusters",
    }


def run_game(chess, engine_module, pgn_module, engine_a, engine_b,
             game_number, white_is_a, args, opening_fen=None, registry=None):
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
    diagnostic_streams = {}
    identities = {"engine_a": {"name": "unknown", "version": "unknown", "author": "unknown", "path": str(engine_a)},
                  "engine_b": {"name": "unknown", "version": "unknown", "author": "unknown", "path": str(engine_b)}}
    activations = {}
    live_engines = {}
    fallback_engines = []
    fallback_errors = []
    failed_color = None
    failure = None
    active_color = None
    timeout_seconds = args.timeout_ms / 1000.0
    tc = getattr(args, "tc", None)
    clocks = {chess.WHITE: tc[0], chess.BLACK: tc[0]} if tc else None
    limit = engine_module.Limit(
        depth=args.depth,
        time=(args.move_time_ms / 1000.0
              if args.move_time_ms is not None else None),
    ) if tc is None else None

    try:
        active_color = chess.WHITE
        white_stream = tempfile.TemporaryFile(mode="w+b")
        diagnostic_streams["engine_a" if white_is_a else "engine_b"] = white_stream
        white_engine = _popen_engine(engine_module, white_path, timeout_seconds, white_stream)
        if registry is not None:
            registry.add(white_engine)
        identities["engine_a" if white_is_a else "engine_b"] = engine_identity(white_engine, white_path)
        configure_engine(white_engine, args, "a" if white_is_a else "b")
        if hasattr(white_engine, "ping"):
            white_engine.ping()
        white_network = (getattr(args, f"engine_{'a' if white_is_a else 'b'}_nnue_file")
                         or args.nnue_file)
        activations["engine_a" if white_is_a else "engine_b"] = _activation(
            white_engine, white_network, timeout_seconds)
        live_engines["engine_a" if white_is_a else "engine_b"] = white_engine
        active_color = chess.BLACK
        black_stream = tempfile.TemporaryFile(mode="w+b")
        diagnostic_streams["engine_b" if white_is_a else "engine_a"] = black_stream
        black_engine = _popen_engine(engine_module, black_path, timeout_seconds, black_stream)
        if registry is not None:
            registry.add(black_engine)
        identities["engine_b" if white_is_a else "engine_a"] = engine_identity(black_engine, black_path)
        configure_engine(black_engine, args, "b" if white_is_a else "a")
        if hasattr(black_engine, "ping"):
            black_engine.ping()
        black_network = (getattr(args, f"engine_{'b' if white_is_a else 'a'}_nnue_file")
                         or args.nnue_file)
        activations["engine_b" if white_is_a else "engine_a"] = _activation(
            black_engine, black_network, timeout_seconds)
        live_engines["engine_b" if white_is_a else "engine_a"] = black_engine
        for _ in range(args.max_plies):
            if board.outcome(claim_draw=True) is not None:
                break
            active_color = board.turn
            active_engine = white_engine if board.turn == chess.WHITE else black_engine
            if tc is not None:
                limit = engine_module.Limit(
                    depth=args.depth,
                    white_clock=clocks[chess.WHITE], black_clock=clocks[chess.BLACK],
                    white_inc=tc[1], black_inc=tc[1])
            move_started = time.monotonic()
            play_result = _play(engine_module, active_engine, board, limit)
            if tc is not None:
                clocks[active_color] -= time.monotonic() - move_started
                if clocks[active_color] < 0:
                    raise TimeForfeit(
                        f"clock flagged: {clocks[active_color] * 1000:.0f} ms")
                clocks[active_color] += tc[1]
            side_key = ("engine_a" if white_is_a else "engine_b") if board.turn == chess.WHITE \
                else ("engine_b" if white_is_a else "engine_a")
            if activations.get(side_key, {}).get("evaluator") == "nnue":
                try:
                    check_info_for_fallback(getattr(play_result, "info", None))
                except EvaluatorFallbackError:
                    fallback_engines.append(side_key)
                    raise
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

    # Post-run re-verification: the isready counter is cumulative, so it also
    # catches a fallback whose per-search record was overwritten or missed.
    for side_key, engine in live_engines.items():
        if (activations.get(side_key, {}).get("evaluator") != "nnue"
                or not hasattr(engine, "protocol") or side_key in fallback_engines):
            continue
        try:
            verify_no_runtime_fallback(engine, timeout=timeout_seconds)
        except Exception as error:
            if failure is None or isinstance(error, EvaluatorFallbackError):
                fallback_engines.append(side_key)
                fallback_errors.append(f"{side_key}: {type(error).__name__}: {error}")
    for engine in (black_engine, white_engine):
        if engine is not None:
            try:
                engine.quit()
            except Exception:
                pass
            if registry is not None:
                registry.discard(engine)
    engine_diagnostics = {}
    for side, stream in diagnostic_streams.items():
        stream.seek(0)
        engine_diagnostics[side] = stream.read().decode("utf-8", errors="replace")
        stream.close()

    if failure is not None:
        is_time_forfeit = isinstance(failure, TimeForfeit) or timeout_error(failure)
        result = result_for_failed_color(chess, failed_color)
        illegal_move = (isinstance(failure, IllegalMove) or
                        "illegal move" in str(failure).lower())
        termination = ("time forfeit" if is_time_forfeit else
                       "illegal move" if illegal_move else "engine crash")
        error_text = f"{type(failure).__name__}: {failure}"
        crash = not is_time_forfeit and not illegal_move
        if isinstance(failure, EvaluatorFallbackError):
            termination = "evaluator fallback"
            crash = False
            fallback_errors.append(error_text)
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

    evaluator_fallback = bool(fallback_engines)
    if evaluator_fallback and failure is None:
        # Games that merely finished with a fallback-contaminated engine keep
        # their played result but are flagged and disqualified from evidence.
        termination = f"{termination}; evaluator fallback"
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
        "evaluator_fallback": evaluator_fallback,
        "evaluator_fallback_engines": sorted(set(fallback_engines)),
        "evaluator_fallback_errors": fallback_errors,
        "time_forfeit": is_time_forfeit,
        "illegal_move": illegal_move,
        "error": error_text,
        "pgn": pgn_text,
        "trajectory_sha256": hashlib.sha256(pgn_text.encode("utf-8")).hexdigest(),
        "OpeningFEN": opening_fen or "startpos",
        "engine_identities": identities,
        "engine_activations": activations,
        "engine_diagnostics_stderr": engine_diagnostics,
    }


def _play(engine_module, engine, board, limit):
    # Request info so per-search ``info string`` fallback records are visible.
    info = getattr(engine_module, "INFO_ALL", None)
    if info is None:
        return engine.play(board, limit)
    return engine.play(board, limit, info=info)


def _activation(engine, network, timeout):
    if not hasattr(engine, "protocol"):
        if network is not None:
            raise RuntimeError("cannot confirm requested NNUE activation in this engine process")
        return {"status": "legacy/unconfirmed-classical", "evaluator": "classical",
                "network_path": None, "network_sha256": None,
                "build_type": None, "build_identity": None}
    return verify_engine_activation(engine, network, timeout=timeout)


def _popen_engine(engine_module, path, timeout, stderr_stream):
    popen = engine_module.SimpleEngine.popen_uci
    if getattr(engine_module, "__name__", None) == "chess.engine":
        return popen(str(path), timeout=timeout, stderr=stderr_stream)
    return popen(str(path), timeout=timeout)


def _manifest_provenance_paths(network, manifest_path):
    if network is None:
        return []
    resolved_manifest = manifest_path or network.with_suffix(".manifest.json")
    manifest = verify_network_manifest(network, resolved_manifest)
    return [Path(resolved_manifest), *[Path(reference["path"]) for reference in
            (manifest.get("checkpoint"), manifest.get("dataset_manifest"), manifest.get("config_manifest"))
            if isinstance(reference, dict) and reference.get("path")]]


def play_schedule(schedule, play, concurrency, finished):
    """Play ``schedule`` and return the game-ordered prefix of results.

    ``play(index, opening_fen, white_is_a, registry)`` plays one game and
    ``finished(games)`` says whether the prefix so far is final (SPRT). With
    ``concurrency`` > 1, games start in index order on worker threads and
    finish in any order, but results join the prefix strictly by index and
    ``finished`` is checked after each one, exactly as a sequential run would.
    When it stops, games still in flight are killed and their results, like
    any already finished beyond the prefix, are discarded. Any exit kills the
    engines of every unfinished game.
    """
    registry = EngineRegistry()
    games = []
    if concurrency == 1:
        try:
            for index, (opening_fen, white_is_a) in enumerate(schedule):
                games.append(play(index, opening_fen, white_is_a, registry))
                if finished(games):
                    break  # engines are closed per game, so stopping here is clean
        except BaseException:
            registry.kill_all()
            raise
        return games
    executor = concurrent.futures.ThreadPoolExecutor(concurrency, thread_name_prefix="match-game")
    pending, completed, next_index = {}, {}, 0
    try:
        while len(games) < len(schedule):
            while next_index < len(schedule) and len(pending) < concurrency:
                opening_fen, white_is_a = schedule[next_index]
                future = executor.submit(play, next_index, opening_fen, white_is_a, registry)
                pending[future] = next_index
                next_index += 1
            done, _ = concurrent.futures.wait(pending, return_when=concurrent.futures.FIRST_COMPLETED)
            for future in done:
                completed[pending.pop(future)] = future.result()
            stop = False
            while len(games) in completed:
                games.append(completed.pop(len(games)))
                if finished(games):
                    stop = True
                    break
            if stop:
                break
    finally:
        registry.kill_all()
        executor.shutdown(wait=True, cancel_futures=True)
    return games


def run_match(args, *, invocation=None, invocation_source="reconstructed"):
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

    pgn_path = args.pgn or args.output.with_suffix(".pgn")
    try:
        collision_inputs = [path for path in (args.engine_a, args.engine_b, args.nnue_file, args.nnue_manifest,
             args.engine_a_nnue_file, args.engine_b_nnue_file, args.engine_a_nnue_manifest,
             args.engine_b_nnue_manifest, args.openings, args.book_file) if path]
        for side in ("a", "b"):
            network = getattr(args, f"engine_{side}_nnue_file") or args.nnue_file
            manifest_path = getattr(args, f"engine_{side}_nnue_manifest") or args.nnue_manifest
            collision_inputs.extend(_manifest_provenance_paths(network, manifest_path))
        validate_artifact_paths(
            collision_inputs,
            [args.output, pgn_path],
        )
    except ValueError as error:
        raise SystemExit(str(error)) from error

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
    sprt = None
    if args.sprt:
        elo0, elo1 = args.sprt
        sprt = {"elo0": elo0, "elo1": elo1, "alpha": args.sprt_alpha, "beta": args.sprt_beta,
                "model": "pentanomial" if args.paired_openings else "trinomial"}

    def play(index, opening_fen, white_is_a, registry):
        return run_game(chess, engine_module, pgn_module, args.engine_a, args.engine_b,
                        index + 1, white_is_a, args, opening_fen, registry=registry)

    def finished(games):
        if not sprt or (args.paired_openings and len(games) % 2):
            return False
        llr = sprt_llr(sprt_counts(games, args.paired_openings), elo0, elo1)
        return sprt_decision(llr, args.sprt_alpha, args.sprt_beta)[2] != "inconclusive"

    concurrency = getattr(args, "concurrency", 1)
    games = play_schedule(schedule, play, concurrency, finished)
    schedule = schedule[:len(games)]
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
        "evaluator_fallbacks": sum(game["evaluator_fallback"] for game in games),
    }
    summary["evidence_valid"] = summary["evaluator_fallbacks"] == 0
    played = len(games)
    score = (summary["engine_a_wins"] + 0.5 * summary["draws"]) / played
    summary.update({"raw_score": score, "corrected_score":
                    (score * played + 0.5) / (played + 1)
                    if score in (0, 1) else score,
                    "relative_elo": score_to_elo(score, played),
                    "relative_elo_interval": elo_interval(score, played)})
    if sprt:
        counts = sprt_counts(games, args.paired_openings)
        llr = sprt_llr(counts, sprt["elo0"], sprt["elo1"])
        lower, upper, outcome = sprt_decision(llr, sprt["alpha"], sprt["beta"])
        sprt.update({"llr": llr, "lower_bound": lower, "upper_bound": upper,
                     "outcome": outcome, "counts": counts, "games_used": played,
                     "pairs_used": played // 2 if args.paired_openings else None})
        summary["sprt"] = sprt
    if openings and args.paired_openings:
        paired = paired_opening_statistics(games)
        summary["paired_opening_uncertainty"] = paired
        clusters = paired["independent_cluster_count"]
        summary["relative_elo"] = paired_score_to_elo(
            paired["opening_cluster_candidate_score"], clusters)
        summary["relative_elo_interval"] = [
            paired_score_to_elo(value, clusters)
            for value in paired["cluster_score_95_interval"]
        ]
        summary["relative_elo_basis"] = "unique_opening_cluster_mean_add_half"
        summary["relative_elo_interval_basis"] = "unique_opening_cluster_95_interval_add_half"
        paired["elo_regularization"] = {
            "method": "add_half",
            "alpha": 0.5,
            "beta": 0.5,
            "sample_unit": "unique_opening_cluster",
            "formula": "(n * score + 0.5) / (n + 1)",
        }
    opening_pairs = [schedule[index][0] for index in range(0, len(schedule), 2)] if args.paired_openings else []
    trajectory_hashes = [game["trajectory_sha256"] for game in games]
    schedule_record = {
        "seed": args.seed,
        "paired": args.paired_openings,
        "schedule_sha256": hashlib.sha256(json.dumps(schedule, separators=(",", ":"),
                                           ensure_ascii=False).encode("utf-8")).hexdigest(),
        "opening_pair_count": len(opening_pairs),
        "unique_opening_pairs": len(set(opening_pairs)),
        "repeated_opening_pairs": len(opening_pairs) - len(set(opening_pairs)),
        "opening_pair_fens": opening_pairs,
        "trajectory_count": len(trajectory_hashes),
        "unique_trajectories": len(set(trajectory_hashes)),
        "repeated_trajectories": len(trajectory_hashes) - len(set(trajectory_hashes)),
        "trajectory_sha256": trajectory_hashes,
    }
    if args.opponent_elo is not None:
        summary["externally_calibrated_elo_estimate"] = args.opponent_elo + summary["relative_elo"]
    identities = {}
    for side, path in (("engine_a", args.engine_a), ("engine_b", args.engine_b)):
        identities[side] = next(
            (game["engine_identities"][side] for game in games
             if game["engine_identities"][side]["name"] != "unknown"),
            {"name": "unknown", "version": "unknown", "author": "unknown", "path": str(path)},
        )
    effective_threads_a = args.engine_a_threads or args.threads
    effective_threads_b = args.engine_b_threads or args.threads

    config = {
        "engine_a": str(args.engine_a),
        "engine_b": str(args.engine_b),
        "games": args.games,
        "depth": args.depth,
        "move_time_ms": args.move_time_ms,
        "tc": args.tc and f"{args.tc[0]:g}+{args.tc[1]:g}",
        "timeout_ms": args.timeout_ms,
        "max_plies": args.max_plies,
        "seed": args.seed,
        "threads": args.threads,
        **({"concurrency": concurrency} if concurrency != 1 else {}),
        "engine_a_threads": effective_threads_a,
        "engine_b_threads": effective_threads_b,
        "engine_a_options": dict(args.engine_a_option),
        "engine_b_options": dict(args.engine_b_option),
        "python": sys.version.split()[0],
        "python_chess": getattr(chess, "__version__", "unknown"),
        "openings": str(args.openings) if args.openings else None,
        "paired_openings": args.paired_openings,
        "opponent_elo": args.opponent_elo,
        **({"sprt": {"elo0": args.sprt[0], "elo1": args.sprt[1],
                     "alpha": args.sprt_alpha, "beta": args.sprt_beta}}
           if args.sprt else {}),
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
            "tc": args.tc and f"{args.tc[0]:g}+{args.tc[1]:g}",
            "timeout_ms": args.timeout_ms, "max_plies": args.max_plies,
            "threads": args.threads, "engine_a_threads": effective_threads_a, "engine_b_threads": effective_threads_b,
        },
        "evaluator": (evaluators["engine_a"] if evaluators["engine_a"]["name"] == "nnue" else
                      {"name": "classical"}),
        "evaluators": evaluators,
        "score_units": {"engine_a": ("integer_runtime_score" if evaluators["engine_a"]["name"] == "nnue" else "classical_centipawns"),
                        "engine_b": ("integer_runtime_score" if evaluators["engine_b"]["name"] == "nnue" else "classical_centipawns")},
        "activation_by_game": [game["engine_activations"] for game in games],
        "evidence_scope": "internal relative match only; not absolute Elo",
    }
    code_paths = [Path(__file__), Path(__file__).parent / "artifacts.py",
                  Path(__file__).parent / "run_record.py", Path(__file__).parent / "uci_activation.py",
                  Path(__file__).parent / "nnue/network_manifest.py", Path(__file__).parent / "nnue/spec.py",
                  Path(__file__).parent / "nnue/format.py"]
    input_paths = {"engine_a": args.engine_a, "engine_b": args.engine_b}
    for key in ("nnue_file", "nnue_manifest", "engine_a_nnue_file", "engine_b_nnue_file",
                "engine_a_nnue_manifest", "engine_b_nnue_manifest", "openings", "book_file"):
        value = getattr(args, key, None)
        if value:
            input_paths[key] = value
    for side in ("a", "b"):
        network = getattr(args, f"engine_{side}_nnue_file") or args.nnue_file
        manifest_path = getattr(args, f"engine_{side}_nnue_manifest") or args.nnue_manifest
        if network:
            for index, path in enumerate(_manifest_provenance_paths(network, manifest_path)):
                input_paths[f"engine_{side}_provenance_{index}"] = path
        if manifest_path:
            input_paths[f"engine_{side}_manifest"] = manifest_path
    run_record = build_run_record(tool="training.match", config=config, seed=args.seed,
                                  invocation=invocation, invocation_source=invocation_source,
                                  input_paths=input_paths, code_paths=code_paths)
    payload = {"config": config, "summary": summary, "schedule": schedule_record,
               "games": games, "run_record": run_record}
    staged = []
    try:
        for destination, content in (
            (args.output, json.dumps(payload, indent=2, sort_keys=True) + "\n"),
            (pgn_path, "\n\n".join(game["pgn"] for game in games) + "\n"),
        ):
            destination.parent.mkdir(parents=True, exist_ok=True)
            fd, name = tempfile.mkstemp(prefix=f".{destination.name}.", suffix=".stage",
                                        dir=destination.parent)
            with open(fd, "w", encoding="utf-8", closefd=True) as stream:
                stream.write(content)
            staged.append((Path(name), destination))
        publish_artifacts(staged)
    finally:
        for source, _ in staged:
            source.unlink(missing_ok=True)
    print(f"match results: {args.output}")
    print(f"match PGNs: {pgn_path}")
    print(json.dumps(summary, sort_keys=True))
    return payload


def main(argv=None):
    actual_argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(actual_argv)
    payload = run_match(args, invocation=actual_argv, invocation_source="captured")
    if payload["summary"]["evaluator_fallbacks"]:
        print(f"REJECTED: {payload['summary']['evaluator_fallbacks']} game(s) hit NNUE runtime "
              "fallback; results are contaminated and are not valid candidate evidence",
              file=sys.stderr)
        raise SystemExit(3)


if __name__ == "__main__":
    main()
