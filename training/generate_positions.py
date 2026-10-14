"""Generate Stockfish-labeled positions from our engine's self-play, in parallel.

Each game starts with a seeded number of uniformly random legal plies, then our
engine plays both sides at a fixed node budget. Every position it reaches is
labeled by the teacher at a fixed depth under the same contract as
``label_with_teacher`` (one thread, MultiPV 1, cache reset per position), so
shards pass the strict ``training.nnue.manifest`` handoff. The teacher scores
also adjudicate games, so each record carries the game result.

Work is split into shards of ``--games-per-shard`` games. Shard ``i`` uses an
RNG seeded from ``(seed, i)``, so it is reproducible on its own and completed
shards are skipped on rerun. Positions repeated within a shard keep only their
first occurrence; cross-shard and cross-source deduplication happen later.
"""

from __future__ import annotations

import argparse
import multiprocessing
import random
import sys
import time
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.label_with_teacher import _teacher_manifest  # noqa: E402
from training.nnue.sample_positions import _phase, zobrist_key  # noqa: E402
from training.position_shards import (  # noqa: E402
    label_transform,
    score_contract,
    sha256_file,
    shard_complete,
    shard_paths,
    write_shard,
)
from training.selfplay import (  # noqa: E402
    SELFPLAY_SOURCE,
    UciEngine,
    _board_fen,
    _engine_options,
    parse_legal_move,
)
from training.teacher import (  # noqa: E402
    MATE_SCORE_CP,
    TARGET_TEMPERATURE_CP,
    TEACHER_PARSER_VERSION,
    UciTeacher,
)


GENERATOR_VERSION = 1
SHARD_PREFIX = "selfplay"
_RESULT_STM = {"1-0": (1, -1), "0-1": (-1, 1), "1/2-1/2": (0, 0)}


def _config_from_args(args: argparse.Namespace) -> dict[str, object]:
    if args.random_plies_min < 0 or args.random_plies_max < args.random_plies_min:
        raise ValueError("random plies must satisfy 0 <= min <= max")
    config: dict[str, object] = {
        "seed": args.seed,
        "games_per_shard": args.games_per_shard,
        "engine_nodes": args.nodes,
        "engine_hash_mb": args.engine_hash,
        "random_plies": [args.random_plies_min, args.random_plies_max],
        "random_move_policy": "uniform_over_uci_sorted_legal_moves",
        "max_plies": args.max_plies,
        "adjudication": {
            "win_cp": args.adjudicate_win_cp,
            "win_plies": args.adjudicate_win_plies,
            "draw_cp": args.adjudicate_draw_cp,
            "draw_plies": args.adjudicate_draw_plies,
            "draw_min_ply": args.adjudicate_draw_min_ply,
            "score_source": "teacher_label_white_pov",
        },
        "dedupe": "first_occurrence_within_shard",
        "teacher_depth": args.teacher_depth,
        "teacher_hash_mb": args.teacher_hash,
        "teacher_timeout_seconds": args.teacher_timeout,
        "output_scale": args.output_scale,
    }
    nnue_file = getattr(args, "engine_nnue_file", None)
    if nnue_file is not None:
        resolved = Path(nnue_file).resolve()
        if not resolved.is_file():
            raise ValueError(f"engine NNUE file not found: {resolved}")
        # Only present when set, so classical shards keep their old manifests.
        config["engine_nnue"] = {"path": str(resolved), "sha256": sha256_file(resolved)}
    return config


def play_game(engine, teacher, rng: random.Random, game_id: str,
              config: dict[str, object]) -> tuple[list[dict[str, object]], str | None]:
    """Play one adjudicated game; return its labeled positions and result."""
    import chess

    board = chess.Board()
    moves: list[str] = []
    low, high = config["random_plies"]
    for _ in range(rng.randint(low, high)):
        legal = sorted(board.legal_moves, key=lambda move: move.uci())
        if not legal:
            break
        move = rng.choice(legal)
        board.push(move)
        moves.append(move.uci())
    if board.is_game_over(claim_draw=True):
        return [], None

    adjudication = config["adjudication"]
    target_scale = 1.0 / float(config["output_scale"])
    engine.new_game()
    records: list[dict[str, object]] = []
    result: str | None = None
    win_streak = draw_streak = 0
    last_win_sign = 0
    while True:
        outcome = board.outcome(claim_draw=True)
        if outcome is not None:
            result = outcome.result()
            break
        if board.ply() >= config["max_plies"]:
            break
        fen = _board_fen(board)
        score = teacher.score(fen, config["teacher_depth"])
        records.append({
            "fen": fen,
            "game_id": game_id,
            "ply": board.ply(),
            "phase": _phase(board, board.ply()),
            "source": SELFPLAY_SOURCE,
            "zobrist": zobrist_key(board),
            "in_check": board.is_check(),
            "teacher_score_cp": score.score_cp,
            "target": score.target,
            "target_scale": target_scale,
            "teacher_depth": score.depth,
            "teacher_score": {"kind": score.kind, "value": score.value},
            "teacher_best_move": score.best_move,
            "white_to_move": board.turn == chess.WHITE,
        })

        white_cp = score.score_cp if board.turn == chess.WHITE else -score.score_cp
        sign = (white_cp > 0) - (white_cp < 0)
        if abs(white_cp) >= adjudication["win_cp"]:
            win_streak = win_streak + 1 if sign == last_win_sign else 1
            last_win_sign = sign
        else:
            win_streak, last_win_sign = 0, 0
        if win_streak >= adjudication["win_plies"]:
            result = "1-0" if sign > 0 else "0-1"
            break
        if board.ply() >= adjudication["draw_min_ply"] and abs(white_cp) <= adjudication["draw_cp"]:
            draw_streak += 1
        else:
            draw_streak = 0
        if draw_streak >= adjudication["draw_plies"]:
            result = "1/2-1/2"
            break

        token = engine.search("startpos moves " + " ".join(moves) if moves else "startpos",
                              nodes=config["engine_nodes"])
        move = parse_legal_move(board, token)
        records[-1]["engine_move"] = token
        board.push(move)
        moves.append(token)

    for record in records:
        white_to_move = record.pop("white_to_move")
        record["game_result"] = result
        record["result_stm"] = (
            None if result is None else _RESULT_STM[result][0 if white_to_move else 1]
        )
    return records, result


def generate_shard(engine, teacher, index: int, output_dir: Path,
                   config: dict[str, object], provenance: dict[str, object]) -> int:
    """Generate and publish one shard; return its record count."""
    data_path, manifest_path = shard_paths(output_dir, SHARD_PREFIX, index)
    rng = random.Random(f"generate-positions:{config['seed']}:{index}")
    seen: set[int] = set()
    results: dict[str, int] = {}
    records: list[dict[str, object]] = []
    for game in range(config["games_per_shard"]):
        game_id = f"gen{GENERATOR_VERSION}-s{config['seed']}-{index:05d}-{game:04d}"
        game_records, result = play_game(engine, teacher, rng, game_id, config)
        results[str(result)] = results.get(str(result), 0) + 1
        for record in game_records:
            if record["zobrist"] not in seen:
                seen.add(record["zobrist"])
                records.append(record)
    target_scale = 1.0 / float(config["output_scale"])
    manifest = dict(provenance)
    manifest["shard_index"] = index
    manifest["game_count"] = config["games_per_shard"]
    manifest["game_results"] = dict(sorted(results.items()))
    manifest["teacher"] = _teacher_manifest(teacher.identity())
    manifest["engine"] = {
        key: value for key, value in engine.identity().items() if key != "stderr_tail"
    }
    manifest["score_contract"] = score_contract(target_scale)
    manifest["label_transform"] = label_transform(target_scale)
    return write_shard(records, data_path, manifest_path, manifest)


def _provenance(config: dict[str, object]) -> dict[str, object]:
    target_scale = 1.0 / float(config["output_scale"])
    here = Path(__file__).resolve()
    return {
        "generator": {"name": "generate_positions", "version": GENERATOR_VERSION},
        "generation_config": config,
        "label_config": {
            "depth": config["teacher_depth"],
            "timeout_seconds": config["teacher_timeout_seconds"],
            "hash_mb": config["teacher_hash_mb"],
            "threads": 1,
            "multipv": 1,
            "cache_reset": "ucinewgame_and_isready_before_each_position",
            # Labels are computed in output-record order.
            "position_order": "input_jsonl_order",
            "output_scale": config["output_scale"],
            "target_scale": target_scale,
            "temperature_cp": TARGET_TEMPERATURE_CP,
            "mate_score_cp": MATE_SCORE_CP,
            "terminal_policy": "game_over_positions_not_recorded",
        },
        "parser": {
            "version": TEACHER_PARSER_VERSION,
            "teacher_source_sha256": sha256_file(here.with_name("teacher.py")),
            "labeler_source_sha256": sha256_file(here),
        },
    }


_worker: dict[str, object] = {}


def _worker_start(engine_path: str, teacher_path: str, config: dict[str, object]) -> None:
    engine = UciEngine(engine_path, timeout=60.0)
    nnue = config.get("engine_nnue")
    network = Path(nnue["path"]) if nnue else None
    engine.configure(_engine_options(config["engine_hash_mb"], 1, network))
    engine.confirm_evaluator(network)
    teacher = UciTeacher(teacher_path, timeout=config["teacher_timeout_seconds"],
                         hash_mb=config["teacher_hash_mb"])
    teacher.__enter__()
    _worker.update(engine=engine, teacher=teacher)


def _worker_run(job: tuple[int, str, dict[str, object], dict[str, object]]) -> tuple[int, int]:
    index, output_dir, config, provenance = job
    count = generate_shard(_worker["engine"], _worker["teacher"], index,
                           Path(output_dir), config, provenance)
    return index, count


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--engine", type=Path, required=True, help="our UCI engine")
    parser.add_argument("--teacher", type=Path, required=True, help="UCI teacher (Stockfish)")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--shards", type=int, required=True,
                        help="generate shards [first-shard, first-shard + shards)")
    parser.add_argument("--first-shard", type=int, default=0)
    parser.add_argument("--games-per-shard", type=int, default=100)
    parser.add_argument("--workers", type=int, default=max(1, (multiprocessing.cpu_count() or 2) - 1))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--nodes", type=int, default=5000, help="engine node budget per move")
    parser.add_argument("--engine-hash", type=int, default=16)
    parser.add_argument("--engine-nnue-file", type=Path, default=None,
                        help="NNUE network for the engine (default: classical)")
    parser.add_argument("--random-plies-min", type=int, default=4)
    parser.add_argument("--random-plies-max", type=int, default=8)
    parser.add_argument("--max-plies", type=int, default=400)
    parser.add_argument("--adjudicate-win-cp", type=int, default=1000)
    parser.add_argument("--adjudicate-win-plies", type=int, default=4)
    parser.add_argument("--adjudicate-draw-cp", type=int, default=10)
    parser.add_argument("--adjudicate-draw-plies", type=int, default=12)
    parser.add_argument("--adjudicate-draw-min-ply", type=int, default=80)
    parser.add_argument("--teacher-depth", type=int, default=9)
    parser.add_argument("--teacher-hash", type=int, default=16)
    parser.add_argument("--teacher-timeout", type=float, default=30.0)
    parser.add_argument("--output-scale", type=float, default=100.0)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.shards < 1 or args.first_shard < 0 or args.games_per_shard < 1 or args.workers < 1:
        print("shards, games-per-shard, and workers must be positive", file=sys.stderr)
        return 2
    try:
        config = _config_from_args(args)
    except ValueError as error:
        print(error, file=sys.stderr)
        return 2
    provenance = _provenance(config)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pending = [
        index for index in range(args.first_shard, args.first_shard + args.shards)
        if not shard_complete(*shard_paths(args.output_dir, SHARD_PREFIX, index))
    ]
    skipped = args.shards - len(pending)
    print(f"generating {len(pending)} shards ({skipped} already complete) "
          f"with {args.workers} workers", file=sys.stderr)
    if not pending:
        return 0
    jobs = [(index, str(args.output_dir), config, provenance) for index in pending]
    started = time.monotonic()
    total = 0
    context = multiprocessing.get_context("spawn")
    with context.Pool(min(args.workers, len(jobs)), initializer=_worker_start,
                      initargs=(str(args.engine), str(args.teacher), config)) as pool:
        for done, (index, count) in enumerate(pool.imap_unordered(_worker_run, jobs), 1):
            total += count
            elapsed = time.monotonic() - started
            print(f"shard {index:05d}: {count} positions | {done}/{len(jobs)} shards, "
                  f"{total} positions, {total / elapsed:.1f} pos/s", file=sys.stderr, flush=True)
    print(f"generated {total} positions in {len(jobs)} shards")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["GENERATOR_VERSION", "generate_shard", "main", "play_game"]
