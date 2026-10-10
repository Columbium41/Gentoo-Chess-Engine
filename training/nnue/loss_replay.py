"""Replay preserved gate games and classify each game's first consequential NNUE error.

The tool has two subcommands:

``scan``
    Legally replays every unique game from a gate's preserved PGNs, records
    source hashes, locates the first consequential candidate error with a
    fixed-node teacher, compares NNUE, classical, and teacher behavior at that
    position with the existing diagnostics helpers, classifies the error as
    evaluation, search behavior, or time/depth, and freezes the cases as a
    hashed JSON suite.

``experiment``
    Replays a frozen suite with the search held fixed (same engine binary,
    fresh hash, fixed depths) while swapping only the evaluator. Every move is
    scored against the suite's frozen teacher child ranking, so no new teacher
    searches are needed.

The frozen suite is selected from the candidate's own losses. It is a
regression/diagnostic suite, not independent strength evidence, and it is
never a training input.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import logging
import os
import sys
import tempfile
import time
from pathlib import Path

import chess
import chess.engine
import chess.pgn

from ..uci_activation import classical_option, verify_engine_activation
from .diagnostics import (
    _completed_analysis, _material_trajectory, _material_units, _reset_engine, _static_eval,
)
from .network_manifest import verify_network_manifest


SCHEMA_VERSION = 1
SUITE_KIND = "nnue-first-error-suite"
REPORT_KIND = "nnue-first-error-report"
EXPERIMENT_KIND = "nnue-first-error-evaluator-swap"

# Explicit thresholds. Scores are teacher search centipawns from the candidate's
# point of view; mate scores are mapped to +/-MATE_CP.
MATE_CP = 10000
ERROR_THRESHOLD_CP = 150      # teacher loss that makes a move consequential
STILL_WINNING_CP = 300        # a move leaving the candidate at/above this is not consequential
CONVERSION_CP = 300           # pre-move teacher score that defines a winning position
MATERIAL_LOSS_UNITS = 2       # pawn-equivalent drop after opponent replies
MATERIAL_WINDOW_PLIES = 4     # candidate move plus up to two opponent replies
TEACHER_SCAN_NODES = 200_000
TEACHER_CHILD_NODES = 100_000
SHORT_DEPTH = 3               # the gate's short-match fixed depth
LONG_EQUIVALENT_DEPTH = 5     # completed depth measured for 500 ms Release NNUE searches
DEEP_EXTRA_DEPTH = 2

SLOTS = ("short-champion", "short-classical", "long-champion", "long-classical")
CLASSES = ("evaluation", "search_behavior", "time_depth", "unresolved")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_sha256(value: object) -> str:
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def write_new_json(path: Path, value: object) -> None:
    """Atomically write JSON, refusing to overwrite an existing artifact."""
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite existing artifact: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".stage", dir=path.parent)
    try:
        with open(fd, "w", encoding="utf-8", closefd=True) as stream:
            json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
        os.link(name, path)  # fails if the destination appeared meanwhile
    finally:
        Path(name).unlink(missing_ok=True)


# --------------------------------------------------------------------------
# Legal replay and deduplication


def game_identity(start_fen: str, moves: list[str]) -> str:
    return hashlib.sha256((start_fen + " " + " ".join(moves)).encode("utf-8")).hexdigest()


def replay_game(game: chess.pgn.Game) -> dict[str, object]:
    """Replay a PGN game move by move, rejecting parse errors or illegal moves."""
    if game.errors:
        raise ValueError(f"PGN parse errors: {game.errors}")
    start_fen = game.headers.get("FEN", chess.STARTING_FEN)
    board = chess.Board(start_fen)
    moves = []
    for ply, move in enumerate(game.mainline_moves(), 1):
        if move not in board.legal_moves:
            raise ValueError(f"illegal move at ply {ply}: {move.uci()}")
        moves.append(move.uci())
        board.push(move)
    result = game.headers.get("Result", "*")
    outcome = board.outcome(claim_draw=True)
    termination = game.headers.get("Termination")
    if termination == "checkmate" and not board.is_checkmate():
        raise ValueError("PGN claims checkmate but the replayed final position is not mate")
    return {"start_fen": start_fen, "moves": moves, "result": result,
            "final_fen": board.fen(), "plies": len(moves),
            "final_outcome": outcome.result() if outcome else None,
            "termination": termination, "legal_replay": True,
            "game_sha256": game_identity(start_fen, moves)}


def load_gate_games(prefix: Path, slots=SLOTS) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Load gate slot PGNs, verify candidate color via slot JSON, deduplicate games."""
    sources = []
    unique: dict[str, dict[str, object]] = {}
    for slot in slots:
        pgn_path = Path(f"{prefix}-{slot}.pgn")
        json_path = Path(f"{prefix}-{slot}.json")
        mode = slot.split("-", 1)[0]
        activations = None
        if json_path.is_file():
            slot_report = json.loads(json_path.read_text(encoding="utf-8"))
            activations = slot_report.get("config", {}).get("activation_by_game")
        source = {"slot": slot, "mode": mode, "pgn": str(pgn_path),
                  "pgn_sha256": sha256_file(pgn_path),
                  "slot_report": str(json_path) if json_path.is_file() else None,
                  "slot_report_sha256": sha256_file(json_path) if json_path.is_file() else None,
                  "games": 0}
        with pgn_path.open(encoding="utf-8") as stream:
            index = 0
            while (game := chess.pgn.read_game(stream)) is not None:
                index += 1
                record = replay_game(game)
                if activations is not None:
                    activation = activations[index - 1]
                    if (activation["engine_a"]["evaluator"] != "nnue" or
                            activation["engine_b"]["evaluator"] != "classical"):
                        raise ValueError(f"{slot} game {index}: engine-a is not the NNUE candidate")
                if {game.headers.get("White"), game.headers.get("Black")} != {"engine-a", "engine-b"}:
                    raise ValueError(f"{slot} game {index}: unexpected player tags")
                nnue_color = "white" if game.headers["White"] == "engine-a" else "black"
                key = record["game_sha256"]
                entry = unique.setdefault(key, {**record, "nnue_color": nnue_color,
                                                "occurrences": [], "modes": []})
                if entry["nnue_color"] != nnue_color:
                    raise ValueError(f"game {key} appears with conflicting candidate colors")
                entry["occurrences"].append({"slot": slot, "round": game.headers.get("Round"),
                                             "index": index})
                if mode not in entry["modes"]:
                    entry["modes"].append(mode)
        source["games"] = index
        sources.append(source)
    games = sorted(unique.values(), key=lambda g: (g["occurrences"][0]["slot"] != "short-champion",
                                                   SLOTS.index(g["occurrences"][0]["slot"]),
                                                   g["occurrences"][0]["index"]))
    for number, game in enumerate(games, 1):
        game["game_id"] = f"g{number:02d}"
    return sources, games


# --------------------------------------------------------------------------
# First consequential error


def board_at(start_fen: str, moves: list[str]) -> chess.Board:
    board = chess.Board(start_fen)
    for move in moves:
        board.push_uci(move)
    return board


def material_balance(board: chess.Board, color: chess.Color) -> int:
    units = _material_units(board)
    balance = units["white"] - units["black"]
    return balance if color == chess.WHITE else -balance


def error_subtype(start_fen: str, moves: list[str], ply_index: int, before_cp: int,
                  color: chess.Color) -> dict[str, object]:
    """Name an error as material loss, failed conversion, or rejected tactical choice."""
    before_board = board_at(start_fen, moves[:ply_index])
    before = material_balance(before_board, color)
    after_replies = []
    for offset in range(2, MATERIAL_WINDOW_PLIES + 1, 2):
        if ply_index + offset <= len(moves):
            after_replies.append(material_balance(board_at(start_fen, moves[:ply_index + offset]), color))
    drop = before - min(after_replies) if after_replies else 0
    if drop >= MATERIAL_LOSS_UNITS:
        kind = "material_loss"
    elif before_cp >= CONVERSION_CP:
        kind = "failed_conversion"
    else:
        kind = "rejected_tactical_choice"
    return {"kind": kind, "material_before": before, "material_drop_units": drop,
            "material_window_plies": MATERIAL_WINDOW_PLIES}


def is_consequential(before_cp: int, after_cp: int) -> bool:
    return before_cp - after_cp >= ERROR_THRESHOLD_CP and after_cp < STILL_WINNING_CP


def find_first_error(game: dict[str, object], score_fn, confirm_fn=None) -> dict[str, object]:
    """Scan candidate moves in order; return the first consequential error.

    ``score_fn(board)`` returns a teacher score for the side to move.
    ``confirm_fn(board, move)`` optionally re-scores the played move with a
    full root-child ranking and returns its teacher loss.
    """
    color = chess.WHITE if game["nnue_color"] == "white" else chess.BLACK
    board = chess.Board(game["start_fen"])
    scan = []
    for index, uci in enumerate(game["moves"]):
        move = chess.Move.from_uci(uci)
        if board.turn == color:
            before = score_fn(board)
            child = board.copy()
            child.push(move)
            after = -terminal_or_score(child, score_fn)
            row = {"ply_index": index, "move": uci, "san": board.san(move),
                   "before_cp": before, "after_cp": after, "loss_cp": before - after}
            scan.append(row)
            if is_consequential(before, after):
                confirmed_loss = confirm_fn(board, move) if confirm_fn else row["loss_cp"]
                row["confirmed_loss_cp"] = confirmed_loss
                if confirmed_loss >= ERROR_THRESHOLD_CP:
                    return {"found": True, "ply_index": index, "move": uci,
                            "before_cp": before, "after_cp": after,
                            "loss_cp": row["loss_cp"], "confirmed_loss_cp": confirmed_loss,
                            "subtype": error_subtype(game["start_fen"], game["moves"], index,
                                                     before, color),
                            "scan": scan}
        board.push(move)
    return {"found": False, "scan": scan}


def terminal_or_score(board: chess.Board, score_fn) -> int:
    """Score for the side to move, handling terminal positions without a search."""
    outcome = board.outcome(claim_draw=True)
    if outcome is not None:
        if outcome.winner is None:
            return 0
        return MATE_CP if outcome.winner == board.turn else -MATE_CP
    return score_fn(board)


# --------------------------------------------------------------------------
# Classification


def teacher_loss(ranking: list[dict[str, object]], move: str | None) -> int | None:
    """Teacher loss of ``move`` against the best move in a frozen teacher ranking."""
    if move is None:
        return None
    scores = {row["move"]: row["score_cp"] for row in ranking}
    if move not in scores:
        return None
    return max(scores.values()) - scores[move]


def is_bad(loss: int | None) -> bool | None:
    return None if loss is None else loss >= ERROR_THRESHOLD_CP


def classify(evidence: dict[str, object]) -> dict[str, str]:
    """Classify an error from teacher losses of controlled re-searches.

    Keys are teacher losses (centipawns) of the move chosen by:
    ``nnue_gate`` (candidate, gate-equivalent depth, fresh hash),
    ``classical_gate`` (classical evaluator, same binary/depth),
    ``nnue_ranking_top`` (best move of the candidate's independent root-child
    ranking at the same depth), ``nnue_deep`` and ``classical_deep`` (two
    plies deeper). ``mode`` is ``short`` (fixed depth) or ``long`` (500 ms).
    """
    bad = {key: is_bad(evidence.get(key)) for key in (
        "nnue_gate", "classical_gate", "nnue_ranking_top", "nnue_deep", "classical_deep")}
    if bad["nnue_gate"] is None:
        return {"class": "unresolved", "reason": "candidate re-search did not complete"}
    if not bad["nnue_gate"]:
        if evidence.get("mode") == "long":
            return {"class": "time_depth",
                    "reason": "fixed-depth fresh-hash candidate search avoids the error; "
                              "the 500 ms game search did not"}
        return {"class": "search_behavior",
                "reason": "same-depth fresh-hash candidate search avoids the error; "
                          "in-game hash/history state produced it"}
    if bad["classical_gate"] is False:
        return {"class": "evaluation",
                "reason": "swapping only the evaluator at the same depth avoids the error"}
    if bad["nnue_ranking_top"] is False:
        return {"class": "search_behavior",
                "reason": "candidate's independent root-child ranking prefers an acceptable "
                          "move but its selective search does not"}
    if bad["nnue_deep"] is False:
        return {"class": "time_depth",
                "reason": "both evaluators fail at gate depth; two more plies fix the candidate"}
    if bad["classical_deep"] is False:
        return {"class": "evaluation",
                "reason": "classical avoids the error two plies deeper; the candidate does not"}
    return {"class": "unresolved", "reason": "both evaluators still fail two plies deeper"}


def dominant_failure(classes: list[str]) -> dict[str, object]:
    counts = collections.Counter(classes)
    ordered = sorted(counts.items(), key=lambda item: (-item[1], CLASSES.index(item[0])))
    total = len(classes)
    if not ordered:
        return {"class": None, "count": 0, "total": 0, "counts": {}}
    return {"class": ordered[0][0], "count": ordered[0][1], "total": total,
            "share": round(ordered[0][1] / total, 4), "counts": dict(ordered),
            "tie": len(ordered) > 1 and ordered[1][1] == ordered[0][1]}


# --------------------------------------------------------------------------
# Engine helpers


def open_engine(path: Path, network: Path | None, timeout: float):
    engine = chess.engine.SimpleEngine.popen_uci(str(path), timeout=timeout)
    options = {"Hash": 16, "Threads": 1}
    if network is not None:
        options["NNUEFile"] = str(Path(network).resolve())
    else:
        options.update(classical_option(engine))
    try:
        engine.configure(options)
        engine.ping()
        try:
            activation = verify_engine_activation(engine, network, timeout=timeout)
        except RuntimeError as error:
            if "evaluator_status" not in str(error):
                raise
            activation = legacy_activation(engine, network, timeout, str(error))
    except BaseException:
        engine.quit()
        raise
    return engine, options, activation


def legacy_activation(engine, network: Path | None, timeout: float, reason: str) -> dict[str, object]:
    """Confirm the evaluator of a pre-S30-07 binary from its ``isready`` info strings.

    Such binaries do not emit ``evaluator_status``; runtime-fallback visibility
    is therefore recorded as unavailable rather than as passed.
    """
    lines = []

    class Ready(chess.engine.BaseCommand[list[str]]):
        def start(self) -> None:
            self._engine.send_line("isready")

        def line_received(self, line: str) -> None:
            lines.append(line)
            if line == "readyok":
                self.result.set_result(lines)
                self.set_finished()

    import asyncio
    future = asyncio.run_coroutine_threadsafe(
        engine.protocol.communicate(lambda proto: Ready(proto)), engine.protocol.loop)
    future.result(timeout=timeout)
    if network is None:
        if "info string evaluator classical" not in lines:
            raise RuntimeError("legacy engine did not confirm the classical evaluator")
        evaluator, path, digest = "classical", None, None
    else:
        expected = f"info string evaluator nnue file {Path(network).resolve()}"
        if expected not in lines:
            raise RuntimeError("legacy engine did not confirm the requested NNUE file")
        evaluator, path, digest = "nnue", str(Path(network).resolve()), sha256_file(network)
    return {"status": "confirmed-legacy-binary", "evaluator": evaluator, "network_path": path,
            "network_sha256": digest, "fallback_visibility": "unavailable: " + reason,
            "evidence_lines": [line for line in lines if line.startswith("info string")]}


def teacher_score(engine, board: chess.Board, nodes: int) -> int:
    _reset_engine(engine, None)
    info = engine.analyse(board, chess.engine.Limit(nodes=nodes))
    return info["score"].pov(board.turn).score(mate_score=MATE_CP)


def teacher_ranking(engine, board: chess.Board, nodes: int) -> list[dict[str, object]]:
    rows = []
    for move in board.legal_moves:
        child = board.copy()
        child.push(move)
        score = -terminal_or_score(child, lambda b: teacher_score(engine, b, nodes))
        rows.append({"move": move.uci(), "san": board.san(move), "score_cp": score})
    rows.sort(key=lambda row: (-row["score_cp"], row["move"]))
    for rank, row in enumerate(rows, 1):
        row["rank"] = rank
    return rows


def fixed_search(engine, board: chess.Board, depth: int, timeout: float) -> dict[str, object]:
    started = time.monotonic()
    info = _completed_analysis(engine, board, depth, timeout, None)
    pv = info.get("pv", [])
    score = info["score"].pov(board.turn)
    return {"depth": info["depth"], "nodes": info["nodes"],
            "best_move": pv[0].uci() if pv else None,
            "pv_uci": [move.uci() for move in pv],
            "score_cp": score.score(mate_score=MATE_CP),
            "pv_material_trajectory": _material_trajectory(board, pv),
            "seconds": round(time.monotonic() - started, 3)}


def root_child_ranking(engine, board: chess.Board, depth: int, timeout: float) -> list[dict[str, object]]:
    """Independent root-child ranking: each child searched at depth-1 with a fresh hash."""
    rows = []
    for move in board.legal_moves:
        child = board.copy()
        child.push(move)
        outcome = child.outcome(claim_draw=True)
        if outcome is not None:
            score = 0 if outcome.winner is None else (MATE_CP if outcome.winner == board.turn else -MATE_CP)
        else:
            info = _completed_analysis(engine, child, depth - 1, timeout, None)
            score = -info["score"].pov(child.turn).score(mate_score=MATE_CP)
        rows.append({"move": move.uci(), "score": score})
    rows.sort(key=lambda row: (-row["score"], row["move"]))
    return rows


def static_child_ranking(engine, board: chess.Board, timeout: float, *, teacher=False) -> list[dict[str, object]]:
    """Static evaluation of every child, aligned to the root side to move."""
    rows = []
    for move in board.legal_moves:
        child = board.copy()
        child.push(move)
        result = _static_eval(engine, child, timeout, teacher=teacher)
        if result.get("status") == "terminal":
            score = 0 if result["kind"] == "draw" else MATE_CP
        elif "raw_score" in result:
            score = -result["raw_score"]
        else:
            score = None
        rows.append({"move": move.uci(), "static_root_pov": score})
    rows.sort(key=lambda row: (row["static_root_pov"] is None, -(row["static_root_pov"] or 0), row["move"]))
    return rows


def root_pov_static(result: dict[str, object], board: chess.Board, root: chess.Color) -> int | None:
    """Convert a static-eval record for ``board`` to the root side's point of view."""
    if result.get("status") == "terminal":
        if result["kind"] == "draw":
            return 0
        return MATE_CP if board.turn != root else -MATE_CP
    if "raw_score" not in result:
        return None
    return result["raw_score"] if board.turn == root else -result["raw_score"]


def pv_leaf_statics(engines: dict[str, object], board: chess.Board, pv: list[str],
                    timeout: float) -> dict[str, object]:
    """Static scores of a PV leaf under every evaluator plus the leaf material change."""
    leaf = board.copy()
    for move in pv:
        leaf.push_uci(move)
    scores = {name: root_pov_static(_static_eval(engine, leaf, timeout, teacher=name == "teacher"),
                                    leaf, board.turn)
              for name, engine in engines.items()}
    return {"leaf_fen": leaf.fen(), "pv_plies": len(pv),
            "material_change_units_root_pov":
                material_balance(leaf, board.turn) - material_balance(board, board.turn),
            "static_root_pov": scores,
            "units": {"nnue": "integer_runtime_score", "classical": "classical_centipawns",
                      "teacher": "stockfish_internal_units"}}


def rank_of(rows: list[dict[str, object]], move: str) -> int | None:
    for rank, row in enumerate(rows, 1):
        if row["move"] == move:
            return rank
    return None


def static_preference(rows: list[dict[str, object]], good: str, bad: str) -> dict[str, object]:
    scores = {row["move"]: row.get("static_root_pov") for row in rows}
    good_score, bad_score = scores.get(good), scores.get(bad)
    if good_score is None or bad_score is None:
        return {"status": "unavailable"}
    return {"status": "available", "teacher_best_static": good_score,
            "played_static": bad_score, "prefers_played": bad_score > good_score,
            "teacher_best_rank": rank_of(rows, good), "played_rank": rank_of(rows, bad),
            "children": len(rows),
            "static_spread": max(v for v in scores.values() if v is not None) -
                             min(v for v in scores.values() if v is not None)}


# --------------------------------------------------------------------------
# Scan


def gate_depth(mode: str) -> int:
    return SHORT_DEPTH if mode == "short" else LONG_EQUIVALENT_DEPTH


def run_scan(gate_prefix: Path, candidate: Path, manifest: Path, engine_path: Path,
             teacher_path: Path, output_dir: Path, *, timeout_ms: int = 120000,
             game_limit: int | None = None, log=sys.stderr) -> dict[str, object]:
    output_dir = Path(output_dir)
    suite_path = output_dir / "first-error-suite.json"
    report_path = output_dir / "first-error-report.json"
    for path in (suite_path, report_path):
        if path.exists():
            raise FileExistsError(f"refusing to overwrite existing artifact: {path}")
    verify_network_manifest(candidate, manifest)
    sources, games = load_gate_games(gate_prefix)
    if game_limit is not None:
        games = games[:game_limit]
    gate_report = Path(f"{gate_prefix}.json")
    timeout = timeout_ms / 1000.0
    engines = {}
    started = time.monotonic()
    config = {
        "thresholds": {"mate_cp": MATE_CP, "error_threshold_cp": ERROR_THRESHOLD_CP,
                       "still_winning_cp": STILL_WINNING_CP, "conversion_cp": CONVERSION_CP,
                       "material_loss_units": MATERIAL_LOSS_UNITS,
                       "material_window_plies": MATERIAL_WINDOW_PLIES},
        "teacher": {"scan_nodes": TEACHER_SCAN_NODES, "child_nodes": TEACHER_CHILD_NODES,
                    "hash_mb": 16, "threads": 1, "hash_cleared_per_search": True,
                    "score_units": "stockfish_search_centipawns; mate -> +/-mate_cp"},
        "depths": {"short": SHORT_DEPTH, "long_equivalent": LONG_EQUIVALENT_DEPTH,
                   "deep_extra": DEEP_EXTRA_DEPTH,
                   "long_equivalent_basis": "500 ms Release NNUE search completed depth 5 "
                                            "on a measured middlegame; fixed for reproducibility"},
        "error_definition": (
            "first candidate move whose teacher loss (pre-move teacher score minus "
            "post-move teacher score, candidate POV, fixed nodes) is >= error_threshold_cp, "
            "leaves the candidate below still_winning_cp, and is confirmed by a full "
            "fixed-node teacher root-child ranking"),
        "classification_rules": classify.__doc__.strip(),
        "timeout_ms": timeout_ms,
    }
    cases, game_rows = [], []
    try:
        engines["nnue"], nnue_options, nnue_activation = open_engine(engine_path, candidate, timeout)
        engines["classical"], classical_options, classical_activation = open_engine(engine_path, None, timeout)
        engines["teacher"], teacher_options, teacher_activation = open_engine(teacher_path, None, timeout)
        teacher = engines["teacher"]
        rankings: dict[str, list[dict[str, object]]] = {}

        def confirm(board, move):
            ranking = teacher_ranking(teacher, board, TEACHER_CHILD_NODES)
            rankings[board.fen()] = ranking
            return teacher_loss(ranking, move.uci())

        for game in games:
            print(f"[loss_replay] {game['game_id']} {game['game_sha256'][:12]} scanning",
                  file=log, flush=True)
            found = find_first_error(game, lambda b: teacher_score(teacher, b, TEACHER_SCAN_NODES),
                                     confirm)
            row = {key: game[key] for key in ("game_id", "game_sha256", "start_fen", "result",
                                               "plies", "termination", "nnue_color",
                                               "occurrences", "modes", "legal_replay", "final_fen")}
            row["teacher_scan"] = found["scan"]
            if not found["found"]:
                row["first_error"] = None
                row["classification"] = {"class": "no_consequential_error"}
                game_rows.append(row)
                continue
            mode = "short" if "short" in game["modes"] else "long"
            depth = gate_depth(mode)
            board = board_at(game["start_fen"], game["moves"][:found["ply_index"]])
            ranking = rankings[board.fen()]
            played = found["move"]
            teacher_best = ranking[0]["move"]
            acceptable = [r["move"] for r in ranking
                          if ranking[0]["score_cp"] - r["score_cp"] < ERROR_THRESHOLD_CP]
            evidence = {"mode": mode}
            diag: dict[str, object] = {}
            for name in ("nnue", "classical"):
                engine = engines[name]
                gate = fixed_search(engine, board, depth, timeout)
                deep = fixed_search(engine, board, depth + DEEP_EXTRA_DEPTH, timeout)
                static = _static_eval(engine, board, timeout)
                statics = static_child_ranking(engine, board, timeout)
                children = root_child_ranking(engine, board, depth, timeout)
                evidence[f"{name}_gate"] = teacher_loss(ranking, gate["best_move"])
                evidence[f"{name}_deep"] = teacher_loss(ranking, deep["best_move"])
                evidence[f"{name}_ranking_top"] = teacher_loss(ranking, children[0]["move"])
                diag[name] = {"static": static, "gate_depth_search": gate, "deep_search": deep,
                              "root_child_ranking": children,
                              "played_rank_in_root_child_ranking": rank_of(children, played),
                              "teacher_best_rank_in_root_child_ranking": rank_of(children, teacher_best),
                              "static_child_ranking": statics,
                              "static_preference": static_preference(statics, teacher_best, played)}
            teacher_static = _static_eval(teacher, board, timeout, teacher=True)
            teacher_statics = static_child_ranking(teacher, board, timeout, teacher=True)
            teacher_root = _completed_analysis(teacher, board, 12, timeout, None)
            diag["teacher"] = {"static": teacher_static, "static_child_ranking": teacher_statics,
                               "static_preference": static_preference(teacher_statics, teacher_best, played),
                               "depth12_pv_uci": [m.uci() for m in teacher_root.get("pv", [])],
                               "depth12_pv_material_trajectory":
                                   _material_trajectory(board, teacher_root.get("pv", [])),
                               "child_ranking_nodes": TEACHER_CHILD_NODES,
                               "child_ranking": ranking}
            for name in ("nnue", "classical"):
                diag[name]["gate_pv_leaf"] = pv_leaf_statics(
                    engines, board, diag[name]["gate_depth_search"]["pv_uci"], timeout)
            classification = classify(evidence)
            case = {
                "id": f"{game['game_id']}-ply{found['ply_index'] + 1}",
                "game_id": game["game_id"], "game_sha256": game["game_sha256"],
                "mode": mode, "nnue_color": game["nnue_color"],
                "start_fen": game["start_fen"], "moves_before": game["moves"][:found["ply_index"]],
                "fen": board.fen(), "ply_index": found["ply_index"],
                "played_move": played, "played_san": board.san(chess.Move.from_uci(played)),
                "teacher_best_move": teacher_best, "teacher_acceptable_moves": acceptable,
                "teacher_child_ranking": [{"move": r["move"], "score_cp": r["score_cp"]} for r in ranking],
                "teacher_scan": {k: found[k] for k in ("before_cp", "after_cp", "loss_cp",
                                                         "confirmed_loss_cp")},
                "error_subtype": found["subtype"]["kind"],
                "gate_equivalent_depth": depth, "deep_depth": depth + DEEP_EXTRA_DEPTH,
                "teacher_losses_cp": {k: v for k, v in evidence.items() if k != "mode"},
                "classification": classification["class"],
                "nnue_gate_pv": diag["nnue"]["gate_depth_search"]["pv_uci"],
                "nnue_gate_pv_leaf": diag["nnue"]["gate_pv_leaf"],
            }
            cases.append(case)
            row["first_error"] = {**{k: found[k] for k in ("ply_index", "move", "before_cp",
                                                          "after_cp", "loss_cp", "confirmed_loss_cp")},
                                  "subtype": found["subtype"]}
            row["classification"] = classification
            row["case_id"] = case["id"]
            row["diagnostics"] = diag
            game_rows.append(row)
            print(f"[loss_replay] {case['id']} {case['played_san']} {case['error_subtype']} "
                  f"-> {classification['class']} {evidence}", file=log, flush=True)
    finally:
        for engine in engines.values():
            try:
                engine.quit()
            except Exception:
                pass
    identity = {
        "gate_report": str(gate_report), "gate_report_sha256": sha256_file(gate_report),
        "sources": sources,
        "candidate": {"network": str(candidate), "network_sha256": sha256_file(candidate),
                      "manifest": str(manifest), "manifest_sha256": sha256_file(manifest)},
        "engine": {"path": str(engine_path), "sha256": sha256_file(engine_path),
                   "nnue_activation": nnue_activation, "classical_activation": classical_activation,
                   "options": {"nnue": nnue_options, "classical": classical_options}},
        "teacher_engine": {"path": str(teacher_path), "sha256": sha256_file(teacher_path),
                           "options": teacher_options, "activation": teacher_activation},
    }
    classes = [case["classification"] for case in cases]
    dominant = dominant_failure(classes)
    suite = {"schema_version": SCHEMA_VERSION, "kind": SUITE_KIND,
             "independence": "selected from the candidate's own gate losses; regression/"
                             "diagnostic use only, not independent strength evidence and "
                             "not a training input",
             **identity, "config": config, "unique_games": len(games),
             "cases": cases, "cases_sha256": canonical_sha256(cases),
             "dominant_failure": dominant}
    report = {"schema_version": SCHEMA_VERSION, "kind": REPORT_KIND, **identity,
              "config": config, "games": game_rows,
              "summary": {"unique_games": len(games), "games_with_error": len(cases),
                          "subtype_counts": dict(collections.Counter(c["error_subtype"] for c in cases)),
                          "class_counts": dict(collections.Counter(classes)),
                          "dominant_failure": dominant,
                          "elapsed_seconds": round(time.monotonic() - started, 1)}}
    write_new_json(suite_path, suite)
    report["suite"] = {"path": str(suite_path), "sha256": sha256_file(suite_path),
                       "cases_sha256": suite["cases_sha256"]}
    write_new_json(report_path, report)
    return report


# --------------------------------------------------------------------------
# Controlled evaluator-swap experiment


def load_suite(path: Path) -> dict[str, object]:
    suite = json.loads(Path(path).read_text(encoding="utf-8"))
    if suite.get("kind") != SUITE_KIND or suite.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("not a first-error suite")
    if canonical_sha256(suite["cases"]) != suite["cases_sha256"]:
        raise ValueError("suite cases do not match their recorded hash")
    for case in suite["cases"]:
        board = board_at(case["start_fen"], case["moves_before"])
        if board.fen() != case["fen"]:
            raise ValueError(f"{case['id']}: replayed FEN does not match frozen FEN")
    return suite


def summarize_arm(rows: list[dict[str, object]]) -> dict[str, object]:
    total = len(rows)
    avoided = sum(1 for row in rows if row["teacher_loss_cp"] is not None and
                  row["teacher_loss_cp"] < ERROR_THRESHOLD_CP)
    repeated = sum(1 for row in rows if row["repeats_played_move"])
    prefers = [row["static_prefers_played"] for row in rows if row["static_prefers_played"] is not None]
    losses = sorted(row["teacher_loss_cp"] for row in rows if row["teacher_loss_cp"] is not None)
    return {"cases": total, "avoided_error": avoided, "repeated_played_move": repeated,
            "static_prefers_played_over_teacher_best": sum(prefers),
            "static_comparisons": len(prefers),
            "median_teacher_loss_cp": losses[len(losses) // 2] if losses else None}


def run_experiment(suite_path: Path, engine_path: Path, arms: list[tuple[str, Path | None]],
                   output: Path, *, timeout_ms: int = 120000, log=sys.stderr) -> dict[str, object]:
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing artifact: {output}")
    suite = load_suite(suite_path)
    timeout = timeout_ms / 1000.0
    started = time.monotonic()
    results = {}
    arm_identity = {}
    for name, network in arms:
        engine, options, activation = open_engine(engine_path, network, timeout)
        arm_identity[name] = {"network": str(network) if network else None,
                              "network_sha256": sha256_file(network) if network else None,
                              "activation": activation, "options": options}
        try:
            for extra in (0, DEEP_EXTRA_DEPTH):
                key = f"{name}@gate+{extra}"
                rows = []
                for case in suite["cases"]:
                    board = board_at(case["start_fen"], case["moves_before"])
                    depth = case["gate_equivalent_depth"] + extra
                    search = fixed_search(engine, board, depth, timeout)
                    statics = static_child_ranking(engine, board, timeout) if extra == 0 else None
                    preference = (static_preference(statics, case["teacher_best_move"], case["played_move"])
                                  if statics is not None else {"status": "not_measured"})
                    loss = teacher_loss(case["teacher_child_ranking"], search["best_move"])
                    rows.append({"case": case["id"], "class": case["classification"], "depth": depth,
                                 "best_move": search["best_move"], "teacher_loss_cp": loss,
                                 "repeats_played_move": search["best_move"] == case["played_move"],
                                 "static_prefers_played": preference.get("prefers_played"),
                                 "nodes": search["nodes"], "seconds": search["seconds"]})
                results[key] = {"rows": rows, "summary": summarize_arm(rows)}
                print(f"[loss_replay] {key}: {results[key]['summary']}", file=log, flush=True)
        finally:
            engine.quit()
    report = {"schema_version": SCHEMA_VERSION, "kind": EXPERIMENT_KIND,
              "hypothesis": "the dominant first-error class is evaluator-driven: with the search "
                            "binary, depth, and hash state held fixed, swapping only the evaluator "
                            "changes whether the frozen error is repeated",
              "controls": "same engine binary and sha256; Hash 16, Threads 1, fresh ucinewgame per "
                          "search; identical fixed depths per case; frozen teacher child ranking",
              "independence": suite["independence"],
              "suite": {"path": str(suite_path), "sha256": sha256_file(suite_path),
                        "cases_sha256": suite["cases_sha256"], "cases": len(suite["cases"])},
              "engine": {"path": str(engine_path), "sha256": sha256_file(engine_path)},
              "arms": arm_identity, "error_threshold_cp": ERROR_THRESHOLD_CP,
              "results": results, "elapsed_seconds": round(time.monotonic() - started, 1)}
    write_new_json(output, report)
    return report


def _arm(value: str) -> tuple[str, Path | None]:
    name, _, path = value.partition("=")
    if not name:
        raise argparse.ArgumentTypeError("arm must be NAME=NETWORK or NAME=classical")
    return name, None if path in ("", "classical") else Path(path)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    sub = parser.add_subparsers(dest="command", required=True)
    scan = sub.add_parser("scan")
    scan.add_argument("--gate-prefix", type=Path, required=True,
                      help="path prefix such as networks/x/selected.gate")
    scan.add_argument("--candidate", type=Path, required=True)
    scan.add_argument("--manifest", type=Path, required=True)
    scan.add_argument("--engine", type=Path, required=True)
    scan.add_argument("--teacher-engine", type=Path, required=True)
    scan.add_argument("--output-dir", type=Path, required=True)
    scan.add_argument("--timeout-ms", type=int, default=120000)
    scan.add_argument("--game-limit", type=int)
    experiment = sub.add_parser("experiment")
    experiment.add_argument("--suite", type=Path, required=True)
    experiment.add_argument("--engine", type=Path, required=True)
    experiment.add_argument("--arm", type=_arm, action="append", required=True)
    experiment.add_argument("--output", type=Path, required=True)
    experiment.add_argument("--timeout-ms", type=int, default=120000)
    args = parser.parse_args(argv)
    # The engine's evaluator/identity info strings are expected; keep stderr readable.
    logging.getLogger("chess.engine").setLevel(logging.ERROR)
    try:
        if args.command == "scan":
            report = run_scan(args.gate_prefix, args.candidate, args.manifest, args.engine,
                              args.teacher_engine, args.output_dir, timeout_ms=args.timeout_ms,
                              game_limit=args.game_limit)
            print(json.dumps(report["summary"], indent=2, sort_keys=True))
        else:
            report = run_experiment(args.suite, args.engine, args.arm, args.output,
                                    timeout_ms=args.timeout_ms)
            print(json.dumps({k: v["summary"] for k, v in report["results"].items()},
                             indent=2, sort_keys=True))
    except (OSError, ValueError) as error:
        print(f"loss replay failed: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
