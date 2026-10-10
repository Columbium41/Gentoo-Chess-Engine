"""Run versioned NNUE evaluation and search diagnostics on curated positions."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import re
import sys
import tempfile
from pathlib import Path

import chess
import chess.engine

from ..artifacts import publish_artifacts, validate_artifact_paths
from ..run_record import build_run_record
from ..uci_activation import (
    EvaluatorFallbackError, check_info_for_fallback, classical_option,
    require_no_fallback, verify_engine_activation, verify_no_runtime_fallback)
from .network_manifest import verify_network_manifest


ROOT = Path(__file__).resolve().parents[2]
POSITIONS = ROOT / "tools/nnue_diagnostic_positions_v2.epd"
REPORT_VERSION = 2
_OPERATION = re.compile(r"^\s*([a-zA-Z_]+)\s+(.+?)\s*$")
_STATIC = re.compile(r"^info string eval raw_score (-?\d+) units (\S+) contract (\S+)$")
_TEACHER_INTERNAL = re.compile(
    r"^NNUE evaluation\s+([+-]?\d+) \(side to move, internal units\)$")
_TEACHER_DISPLAY = re.compile(r"^Final evaluation\s+([+-]?\d+(?:\.\d+)?) \(white side\).*$")
_MATERIAL_VALUES = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3,
                    chess.ROOK: 5, chess.QUEEN: 9}


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _resolve_reference(owner: Path, value: str) -> Path:
    path = Path(value).expanduser()
    if path.is_absolute():
        return path.resolve()
    for candidate in (ROOT / path, owner.parent / path):
        if candidate.exists():
            return candidate.resolve()
    return (ROOT / path).resolve()


def _suite_provenance(path: Path, output: Path) -> tuple[dict[str, object], list[Path]]:
    """Load and verify an optional suite sidecar and its declared base-suite chain."""
    record: dict[str, object] = {
        "path": str(path.resolve()), "sha256": _sha256(path),
        "version": "unknown", "kind": "unknown",
    }
    inputs: list[Path] = []
    sidecar = path.with_suffix(".json")
    if not sidecar.is_file():
        return record, inputs
    inputs.append(sidecar)
    metadata = json.loads(sidecar.read_text(encoding="utf-8"))
    suite_meta = metadata.get("suite")
    if not isinstance(suite_meta, dict):
        raise ValueError(f"suite metadata is missing suite identity: {sidecar}")
    declared_path = suite_meta.get("path")
    declared_hash = suite_meta.get("sha256")
    if not isinstance(declared_path, str) or _resolve_reference(sidecar, declared_path) != path.resolve():
        raise ValueError(f"suite metadata path does not identify the EPD: {sidecar}")
    if declared_hash != record["sha256"]:
        raise ValueError(f"suite metadata checksum does not match EPD: {sidecar}")
    version = metadata.get("suite_version", "unknown")
    record.update({"version": version if isinstance(version, int) else "unknown",
                   "kind": metadata.get("kind", "unknown"),
                   "metadata_path": str(sidecar.resolve()),
                   "metadata_sha256": _sha256(sidecar)})
    source_pgn = metadata.get("source_pgn")
    if "source_pgn" in metadata and not isinstance(source_pgn, dict):
        raise ValueError(f"suite source-PGN provenance must be an object: {sidecar}")
    if isinstance(source_pgn, dict):
        source_value = source_pgn.get("path")
        declared_source_hash = source_pgn.get("sha256")
        if not isinstance(source_value, str) or not isinstance(declared_source_hash, str) or not re.fullmatch(
                r"[0-9a-fA-F]{64}", declared_source_hash):
            raise ValueError(f"suite source-PGN provenance needs a path and SHA-256: {sidecar}")
        source_path = _resolve_reference(sidecar, source_value)
        validate_artifact_paths((source_path,), (output,))
        source_record: dict[str, object] = {
            "path": str(source_path), "sha256": declared_source_hash.lower(),
            "declared_sha256": declared_source_hash.lower(),
            "verification": "identity_only", "verified_sha256": None,
        }
        if source_path.is_file():
            actual_source_hash = _sha256(source_path)
            if actual_source_hash != declared_source_hash.lower():
                raise ValueError(f"source-PGN checksum does not match provenance: {source_path}")
            source_record.update({"verification": "verified_local",
                                  "verified_sha256": actual_source_hash})
        record["source_pgn"] = source_record
        inputs.append(source_path)

    base = metadata.get("base_suite")
    if isinstance(base, dict):
        base_path = _resolve_reference(sidecar, base.get("path", ""))
        base_meta_value = base.get("provenance")
        base_meta_path = (_resolve_reference(sidecar, base_meta_value)
                          if isinstance(base_meta_value, str) else None)
        referenced = [base_path, *([base_meta_path] if base_meta_path else [])]
        validate_artifact_paths(referenced, (output,))
        if not base_path.is_file() or _sha256(base_path) != base.get("sha256"):
            raise ValueError(f"base-suite checksum does not match provenance: {base_path}")
        base_record: dict[str, object] = {
            "path": str(base_path), "sha256": _sha256(base_path),
            "version": base.get("suite_version", "unknown"),
        }
        if base_meta_path is not None:
            if not base_meta_path.is_file() or _sha256(base_meta_path) != base.get("provenance_sha256"):
                raise ValueError(f"base-suite metadata checksum does not match provenance: {base_meta_path}")
            base_metadata = json.loads(base_meta_path.read_text(encoding="utf-8"))
            base_suite_meta = base_metadata.get("suite")
            if (not isinstance(base_suite_meta, dict) or
                    base_suite_meta.get("sha256") != base.get("sha256") or
                    base_metadata.get("suite_version") != base_record["version"]):
                raise ValueError(f"base-suite metadata does not match its declared version/hash: {base_meta_path}")
            inputs.append(base_meta_path)
            base_record.update({"version": base_metadata["suite_version"],
                                "kind": base_metadata.get("kind", "unknown"),
                                "metadata_path": str(base_meta_path),
                                "metadata_sha256": _sha256(base_meta_path)})
        inputs.append(base_path)
        record["base_suite"] = base_record
    return record, inputs


def _api_invocation(candidate: Path, manifest: Path, classical_engine: Path,
                    teacher_engine: Path, output: Path, positions: Path,
                    depth: int | None, timeout_ms: int) -> list[str]:
    """Describe this API call without inheriting the caller's unrelated argv."""
    argv = ["training.nnue.diagnostics.run_diagnostics",
            "--candidate", str(candidate), "--manifest", str(manifest),
            "--classical-engine", str(classical_engine),
            "--teacher-engine", str(teacher_engine), "--positions", str(positions),
            "--timeout-ms", str(timeout_ms), "--output", str(output)]
    if depth is not None:
        argv.extend(("--depth", str(depth)))
    return argv


def load_diagnostics(path: Path = POSITIONS) -> list[dict[str, object]]:
    positions = []
    seen = set()
    required = {"quiet_material_advantage", "poisoned_capture", "recapture",
                "hanging_piece_avoidance", "several_ply_material_change",
                "endgame_conversion"}
    categories = set()
    colors = set()
    for number, raw in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        fen = line.split(";", 1)[0].strip()
        fields = {}
        for operation in line.split(";")[1:]:
            match = _OPERATION.fullmatch(operation)
            if match:
                key, value = match.groups()
                fields[key] = value[1:-1] if value.startswith('"') and value.endswith('"') else value
        if not {"id", "category", "bm", "depth"} <= fields.keys():
            raise ValueError(f"{path}:{number}: expected id, category, bm, and depth")
        if fields["id"] in seen:
            raise ValueError(f"{path}:{number}: duplicate diagnostic id {fields['id']}")
        seen.add(fields["id"])
        try:
            board = chess.Board(fen)
            if not board.is_valid():
                raise ValueError("invalid board")
            depth = int(fields["depth"])
            if depth < 2:
                raise ValueError("depth must be at least 2")
            best = chess.Move.from_uci(fields["bm"])
            acceptable = [chess.Move.from_uci(move) for move in fields.get("am", fields["bm"]).split()]
        except (ValueError, TypeError) as error:
            raise ValueError(f"{path}:{number}: invalid FEN, move, or depth: {error}") from error
        if best not in board.legal_moves or any(move not in board.legal_moves for move in acceptable):
            raise ValueError(f"{path}:{number}: illegal reference move")
        setup_moves = fields.get("setup", "").split()
        previous_capture_square = None
        if setup_moves:
            replay = chess.Board(fields.get("start")) if fields.get("start") else chess.Board()
            try:
                for token in setup_moves:
                    move = chess.Move.from_uci(token)
                    if move not in replay.legal_moves:
                        raise ValueError(f"illegal setup move {token}")
                    is_capture = replay.is_capture(move)
                    capture_target = move.to_square if is_capture else None
                    previous_capture_square = None
                    replay.push(move)
                    if is_capture:
                        previous_capture_square = chess.square_name(capture_target)
            except ValueError as error:
                raise ValueError(f"{path}:{number}: invalid setup line: {error}") from error
            if replay.fen() != board.fen():
                raise ValueError(f"{path}:{number}: setup line does not reach the declared FEN")
        avoid = chess.Move.from_uci(fields["avoid"]) if "avoid" in fields else None
        if avoid is not None and avoid not in board.legal_moves:
            raise ValueError(f"{path}:{number}: illegal avoid move")
        if fields["category"] == "recapture" and (
                previous_capture_square is None or not any(
                    move.to_square == chess.parse_square(previous_capture_square) and
                    board.is_capture(move) for move in acceptable)):
            raise ValueError(f"{path}:{number}: recapture position needs a replayed prior capture and recapture move")
        if best not in acceptable:
            acceptable.insert(0, best)
        positions.append({"id": fields["id"], "category": fields["category"],
                          "fen": board.fen(), "best_move": best.uci(),
                          "acceptable_moves": [move.uci() for move in acceptable],
                          "avoid_move": avoid.uci() if avoid else None,
                          "setup_moves": setup_moves, "previous_capture_square": previous_capture_square,
                          "depth": depth,
                          "side_to_move": "white" if board.turn else "black"})
        categories.add(fields["category"])
        colors.add(board.turn)
    if not positions:
        raise ValueError(f"diagnostic suite is empty: {path}")
    missing = required - categories
    if missing:
        raise ValueError(f"diagnostic suite is missing categories: {', '.join(sorted(missing))}")
    if colors != {chess.WHITE, chess.BLACK}:
        raise ValueError("diagnostic suite must include both sides to move")
    return positions


def _static_eval(engine, board: chess.Board, timeout: float, *, teacher=False) -> dict[str, object]:
    outcome = board.outcome(claim_draw=True)
    if outcome is not None:
        if outcome.winner is None:
            return {"status": "terminal", "kind": "draw", "units": "terminal_draw",
                    "reason": outcome.result(), "perspective": "side_to_move"}
        return {"status": "terminal", "kind": "mate", "units": "mate_moves",
                "value": 0,
                "perspective": "side_to_move", "reason": outcome.result()}
    protocol = engine.protocol
    captured: list[str] = []

    class EvalCommand(chess.engine.BaseCommand[dict[str, object]]):
        def start(self) -> None:
            self._engine.send_line(f"position fen {board.fen()}")
            self._engine.send_line("eval")
            self._engine.send_line("isready")

        def line_received(self, line: str) -> None:
            captured.append(line)
            if line == "readyok":
                self.result.set_result({"lines": captured})
                self.set_finished()

    future = asyncio.run_coroutine_threadsafe(
        protocol.communicate(lambda proto: EvalCommand(proto)), protocol.loop)
    try:
        result = future.result(timeout=timeout)
    except TimeoutError as error:
        future.cancel()
        raise TimeoutError("timed out waiting for public static eval response") from error
    require_no_fallback(result["lines"])
    if teacher:
        output = {"perspective": "side_to_move"}
        for line in result["lines"]:
            internal = _TEACHER_INTERNAL.fullmatch(line)
            if internal:
                output.update({"raw_score": int(internal.group(1)),
                               "units": "stockfish_internal_units",
                               "contract": "stockfish19-eval-v1",
                               "evidence_line": line})
            displayed = _TEACHER_DISPLAY.fullmatch(line)
            if displayed:
                output["displayed_final_evaluation"] = {
                    "value": float(displayed.group(1)), "units": "stockfish_display_pawns",
                    "perspective": "white", "contract": "Stockfish eval display",
                    "evidence_line": line,
                }
        return {"status": "available", **output} if "raw_score" in output else {
            "status": "unavailable",
            "reason": "teacher eval output did not contain Stockfish internal side-to-move score",
        }
    for line in result["lines"]:
        match = _STATIC.fullmatch(line)
        if match:
            return {"raw_score": int(match.group(1)), "units": match.group(2),
                    "contract": match.group(3), "perspective": "side_to_move",
                    "evidence_line": line}
    raise ValueError("engine eval command returned no public full-evaluator score")


def _score_record(score: chess.engine.Score, units: str, *,
                  mate_distance_origin="scored_position") -> dict[str, object]:
    value = score.score()
    if value is None:
        mate = score.mate()
        return {"kind": "mate", "mate_in_moves": mate,
                "winner": "root" if mate is not None and mate > 0 else "opponent",
                "mate_distance_origin": mate_distance_origin, "units": "mate_moves"}
    return {"kind": "raw_score", "value": value, "units": units}


def _ranking_class(score: dict[str, object]) -> tuple[str, tuple[int, int]]:
    """Return a non-cp mate class and an ordering key without mate_score surrogates."""
    if score.get("kind") == "mate":
        mate = score.get("mate_in_moves")
        if not isinstance(mate, int):
            raise ValueError("mate score has no integral mate distance")
        if score.get("winner") == "root":
            return "winning_mate", (3, -abs(mate))
        return "losing_mate", (1, abs(mate))
    if score.get("kind") == "draw":
        return "numeric", (2, 0)
    value = score.get("value")
    if not isinstance(value, int):
        raise ValueError("numeric root score has no integer centipawn value")
    return "numeric", (2, value)


def _acceptable_root_moves(ranking: list[dict[str, object]], tolerance_cp: int = 20) -> list[str]:
    """Apply cp tolerance only to numeric scores and keep mate distance classes separate."""
    if not ranking:
        return []
    best = ranking[0]
    score = best["score"]
    category = best.get("_ranking_class")
    if category == "winning_mate":
        return [row["move"] for row in ranking if row.get("_ranking_class") == category]
    if category == "losing_mate":
        distance = abs(score["mate_in_moves"])
        return [row["move"] for row in ranking
                if row.get("_ranking_class") == category and
                abs(row["score"]["mate_in_moves"]) == distance]
    best_value = best["_ordering_value"]
    return [row["move"] for row in ranking
            if row.get("_ranking_class") == "numeric" and
            row["_ordering_value"] >= best_value - tolerance_cp]


def _material_units(board: chess.Board) -> dict[str, int]:
    """Count board material using explicit pawn-equivalent piece values."""
    return {"white": sum(len(board.pieces(piece, chess.WHITE)) * value
                          for piece, value in _MATERIAL_VALUES.items()),
            "black": sum(len(board.pieces(piece, chess.BLACK)) * value
                          for piece, value in _MATERIAL_VALUES.items())}


def _material_trajectory(board: chess.Board, pv: list[chess.Move]) -> list[dict[str, object]]:
    """Replay a principal variation and report material changes from root POV."""
    replay = board.copy()
    root_sign = 1 if board.turn == chess.WHITE else -1
    trajectory = []
    for ply, move in enumerate(pv, 1):
        if move not in replay.legal_moves:
            raise ValueError(f"principal variation has illegal move at ply {ply}: {move.uci()}")
        mover = replay.turn
        moving_piece = replay.piece_at(move.from_square)
        en_passant = replay.is_en_passant(move)
        capture_square = move.to_square + (-8 if mover == chess.WHITE else 8) if en_passant else move.to_square
        captured = replay.piece_at(capture_square) if replay.is_capture(move) else None
        before = _material_units(replay)
        before_balance = before["white"] - before["black"]
        san = replay.san(move)
        replay.push(move)
        after = _material_units(replay)
        after_balance = after["white"] - after["black"]
        trajectory.append({
            "ply": ply, "move": move.uci(), "san": san,
            "mover": "white" if mover == chess.WHITE else "black",
            "moving_piece": moving_piece.symbol() if moving_piece else None,
            "captured_piece": captured.symbol() if captured else None,
            "capture_square": chess.square_name(capture_square) if captured else None,
            "en_passant": en_passant,
            "promotion": chess.piece_name(move.promotion) if move.promotion else None,
            "material_units": "pawn_equivalents (pawn=1, knight/bishop=3, rook=5, queen=9)",
            "material_before": before, "material_after": after,
            "material_balance_change_root_pov": (after_balance - before_balance) * root_sign,
        })
    return trajectory


def _static_child_delta(parent: dict[str, object], child: dict[str, object],
                        parent_turn: chess.Color, child_turn: chess.Color,
                        root_turn: chess.Color) -> dict[str, object]:
    """Compare compatible parent and child static scores after root-POV alignment."""
    record: dict[str, object] = {"status": "not_comparable", "parent": parent, "child": child}
    if parent.get("status", "available") != "available" or child.get("status", "available") != "available":
        record["reason"] = "parent or child static score is unavailable or terminal"
        return record
    parent_score, child_score = parent.get("raw_score"), child.get("raw_score")
    units, contract = parent.get("units"), parent.get("contract")
    if (not isinstance(parent_score, (int, float)) or isinstance(parent_score, bool) or
            not isinstance(child_score, (int, float)) or isinstance(child_score, bool)):
        record["reason"] = "static result does not contain two numeric raw scores"
        return record
    if units != child.get("units") or contract != child.get("contract"):
        record["reason"] = "parent and child static score contracts differ"
        return record
    parent_root = parent_score * (1 if parent_turn == root_turn else -1)
    child_root = child_score * (1 if child_turn == root_turn else -1)
    record.update({"status": "available", "kind": "static_score_delta",
                   "delta_child_minus_parent": child_root - parent_root,
                   "parent_score_root_pov": parent_root, "child_score_root_pov": child_root,
                   "units": units, "contract": contract, "perspective": "root_side_to_move"})
    return record


def _reset_engine(engine, timeout):
    engine.protocol.send_line("ucinewgame")
    engine.ping()


def _completed_analysis(engine, board, depth, timeout, units):
    outcome = board.outcome(claim_draw=True)
    if outcome is not None:
        terminal = "checkmate" if board.is_checkmate() else "draw"
        return {"terminal": terminal, "winner": ("white" if outcome.winner else "black")
                if outcome.winner is not None else None,
                "depth": 0, "nodes": 0, "pv": [],
                "score": chess.engine.PovScore(chess.engine.Cp(0), board.turn)}
    _reset_engine(engine, timeout)
    info = engine.analyse(board, chess.engine.Limit(depth=depth), info=chess.engine.INFO_ALL,
                          multipv=1)
    for item in (info if isinstance(info, list) else [info]):
        check_info_for_fallback(item)
    if isinstance(info, list):
        if len(info) != 1:
            raise ValueError("single-PV search returned an unexpected number of lines")
        info = info[0]
    if info.get("multipv", 1) != 1:
        raise ValueError("search returned a secondary principal variation")
    if info.get("lowerbound") or info.get("upperbound"):
        raise ValueError("search returned a bound, not an exact score")
    if info.get("depth") != depth or not isinstance(info.get("nodes"), int) or info["nodes"] < 1:
        raise ValueError(f"search did not complete depth {depth} with node count")
    pv = info.get("pv", [])
    if not pv or pv[0] not in board.legal_moves or info.get("score") is None:
        raise ValueError("search returned no legal principal move or score")
    return info


def _rank_root_moves(engine, board, depth, timeout, units):
    root_moves = []
    for move in list(board.legal_moves):
        child = board.copy()
        child.push(move)
        info = _completed_analysis(engine, child, depth - 1, timeout, units)
        if info.get("terminal") == "checkmate":
            score = {"kind": "mate", "mate_in_moves": 1, "winner": "root",
                     "mate_distance_origin": "root_position", "units": "mate_moves"}
            root_moves.append({"move": move.uci(), "score": score,
                               "_ordering_value": None, "_ranking_class": "winning_mate",
                               "_ranking_key": (3, -1), "child_depth": 0,
                               "nodes": 0, "terminal": "checkmate"})
            continue
        if info.get("terminal") == "draw":
            root_moves.append({"move": move.uci(), "score": {"kind": "draw", "value": 0,
                               "units": "terminal_draw_score"},
                               "_ordering_value": 0, "_ranking_class": "numeric",
                               "_ranking_key": (2, 0), "child_depth": 0,
                               "nodes": 0, "terminal": "draw"})
            continue
        score = info["score"].pov(board.turn)
        score_record = _score_record(score, units, mate_distance_origin="child_position")
        category, key = _ranking_class(score_record)
        root_moves.append({"move": move.uci(), "score": score_record,
                           "_ordering_value": score_record.get("value") if category == "numeric" else None,
                           "_ranking_class": category, "_ranking_key": key,
                           "child_depth": info["depth"], "nodes": info["nodes"]})
    root_moves.sort(key=lambda row: row["_ranking_key"], reverse=True)
    for rank, row in enumerate(root_moves, 1):
        row["rank"] = rank
    return root_moves


def run_diagnostics(candidate: Path, manifest: Path, classical_engine: Path,
                    teacher_engine: Path, output: Path, *, depth: int | None = None,
                    timeout_ms: int = 30000, positions: Path = POSITIONS,
                    invocation=None, invocation_source="reconstructed") -> dict[str, object]:
    if timeout_ms < 1:
        raise ValueError("timeout-ms must be positive")
    if depth is not None and depth < 2:
        raise ValueError("diagnostic depth must be at least 2")
    candidate, manifest, classical_engine, teacher_engine, output = map(
        Path, (candidate, manifest, classical_engine, teacher_engine, output))
    positions = Path(positions)
    candidate_manifest = verify_network_manifest(candidate, manifest)
    suite_sidecar = positions.with_suffix(".json")
    suite_read_paths = [positions, *([suite_sidecar] if suite_sidecar.is_file() else [])]
    validate_artifact_paths((candidate, manifest, classical_engine, teacher_engine,
                             *suite_read_paths), (output,))
    suite, suite_provenance_inputs = _suite_provenance(positions, output)
    cases = load_diagnostics(positions)
    provenance_inputs = [Path(reference["path"]) for reference in
                         (candidate_manifest.get("checkpoint"), candidate_manifest.get("dataset_manifest"),
                          candidate_manifest.get("config_manifest"))
                         if isinstance(reference, dict) and reference.get("path")]
    validate_artifact_paths((candidate, manifest, classical_engine, teacher_engine,
                             *suite_read_paths, *suite_provenance_inputs,
                             *provenance_inputs), (output,))
    output.parent.mkdir(parents=True, exist_ok=True)
    run_invocation = invocation
    if run_invocation is None and invocation_source == "reconstructed":
        run_invocation = _api_invocation(candidate, manifest, classical_engine,
                                         teacher_engine, output, positions, depth, timeout_ms)
    run_record = build_run_record(
        tool="training.nnue.diagnostics",
        config={"depth_override": depth, "timeout_ms": timeout_ms,
                "positions": str(positions.resolve()), "candidate": str(candidate.resolve()),
                "manifest": str(manifest.resolve())},
        invocation=run_invocation, invocation_source=invocation_source,
        input_paths={"candidate": candidate, "manifest": manifest,
                     "classical_engine": classical_engine, "teacher_engine": teacher_engine,
                     "positions": positions,
                     **{f"suite_provenance_{i}": path for i, path in enumerate(
                         [*suite_read_paths[1:], *suite_provenance_inputs])},
                     **{f"network_provenance_{i}": path for i, path in enumerate(provenance_inputs)}},
        code_paths=[Path(__file__), Path(__file__).parent / "network_manifest.py",
                    Path(__file__).parent / "spec.py", Path(__file__).parent / "format.py",
                    Path(__file__).parents[1] / "artifacts.py", Path(__file__).parents[1] / "run_record.py",
                    Path(__file__).parents[1] / "uci_activation.py"])
    report: dict[str, object] = {
        "run_record": run_record,
        "diagnostic_report_version": REPORT_VERSION,
        "kind": "nnue-strength-diagnostics",
        "suite": {**suite, "position_count": len(cases)},
        "candidate": {"network": str(candidate.resolve()),
                      "network_sha256": _sha256(candidate),
                      "manifest": str(manifest.resolve()),
                      "manifest_sha256": _sha256(manifest),
                      "checkpoint_sha256": candidate_manifest["checkpoint"]["sha256"]},
        "engines": {}, "positions": [], "status": "failed", "blocking_errors": [],
        "evaluator_fallback": None,
        "score_contract": {"nnue": "integer_runtime_score; UCI cp token is raw score",
                           "classical": "classical_centipawns",
                           "teacher_static": "stockfish_internal_units",
                           "teacher_search": "stockfish_search_centipawns; mate moves separate"},
    }
    engines = {}
    timeout = timeout_ms / 1000.0
    try:
        for name, path, network, units in (
            ("nnue", classical_engine, candidate, "integer_runtime_score"),
            ("classical", classical_engine, None, "classical_centipawns"),
            ("teacher", teacher_engine, None, "stockfish_search_centipawns"),
        ):
            engine = chess.engine.SimpleEngine.popen_uci(str(path), timeout=timeout)
            engines[name] = engine
            requested = {"Hash": 16, "Threads": 1}
            if network is not None:
                requested["NNUEFile"] = str(network.resolve())
            else:
                requested.update(classical_option(engine))
            engine.configure(requested)
            engine.ping()
            activation = verify_engine_activation(engine, network, timeout=timeout)
            report["engines"][name] = {"path": str(path.resolve()), "sha256": _sha256(path),
                                       "activation": activation, "score_units": units,
                                       "configured_options": requested,
                                       "effective_multipv": 1}
        for case in cases:
            if depth is not None:
                case = {**case, "depth": depth}
            board = chess.Board(case["fen"])
            record = {**case, "engines": {}}
            for name, engine in engines.items():
                units = report["engines"][name]["score_units"]
                try:
                    if name == "teacher":
                        static = _static_eval(engine, board, timeout, teacher=True)
                    else:
                        static = {"status": "available", **_static_eval(engine, board, timeout)}
                    root = _completed_analysis(engine, board, case["depth"], timeout, units)
                    root_score = root["score"].pov(board.turn)
                    ranking = _rank_root_moves(engine, board, case["depth"], timeout, units)
                    pv = root.get("pv", [])
                    pv_trajectory = _material_trajectory(board, pv)
                    teacher_acceptable = None
                    if name == "teacher":
                        teacher_acceptable = _acceptable_root_moves(ranking, tolerance_cp=20)
                        if any(move not in teacher_acceptable for move in case["acceptable_moves"]):
                            raise ValueError("declared acceptable move set failed Stockfish 20-cp check")
                        if case.get("avoid_move") and case["avoid_move"] in teacher_acceptable:
                            raise ValueError("poisoned capture was not rejected by Stockfish reference")
                    captures = []
                    for item in ranking:
                        move = chess.Move.from_uci(item["move"])
                        if board.is_capture(move):
                            child_board = board.copy()
                            child_board.push(move)
                            if name == "teacher":
                                child_static = _static_eval(engine, child_board, timeout, teacher=True)
                            else:
                                child_static = {"status": "available",
                                                **_static_eval(engine, child_board, timeout)}
                            captures.append({"move": item["move"], "rank": item["rank"],
                                             "searched_score_delta_basis":
                                                 "searched child score minus searched root score; both root POV",
                                             "score_delta_from_root": ({"kind": "raw_score",
                                                "value": item["score"].get("value") -
                                                root_score.score(mate_score=30000), "units": units}
                                                if item["score"].get("kind") == "raw_score" and
                                                root_score.score() is not None else
                                                {"kind": "mate_comparison", "value": None,
                                                 "units": "mate_moves"}),
                                             "static_score_delta": _static_child_delta(
                                                 static, child_static, board.turn,
                                                 child_board.turn, board.turn),
                                             "reference_match": item["move"] in case["acceptable_moves"]})
                        item.pop("_ordering_value", None)
                        item.pop("_ranking_class", None)
                        item.pop("_ranking_key", None)
                    record["engines"][name] = {
                        "static": static, "searched": {"depth": root["depth"], "nodes": root["nodes"],
                            "score": _score_record(root_score, units,
                                                   mate_distance_origin="root_position"),
                            "best_move": pv[0].uci() if pv else None,
                            "pv_uci": [move.uci() for move in pv],
                            "pv_material_trajectory": pv_trajectory,
                            "acceptable_move": bool(pv and pv[0] in
                                                     [chess.Move.from_uci(move) for move in case["acceptable_moves"]])},
                        "root_move_ranking": ranking, "capture_deltas": captures,
                        **({"teacher_verified_acceptable_moves": teacher_acceptable,
                           "acceptable_move_tolerance_cp": 20} if teacher_acceptable is not None else {}),
                    }
                except Exception as error:
                    message = f"{case['id']} {name}: {type(error).__name__}: {error}"
                    report["blocking_errors"].append(message)
                    record["engines"][name] = {"error": message}
                    if isinstance(error, EvaluatorFallbackError):
                        report["evaluator_fallback"] = {"case": case["id"], "engine": name,
                                                        "error": message}
                        record["engines"][name]["evaluator_fallback"] = True
                        break
            if report["evaluator_fallback"] is None:
                # The runtime counter is cumulative, so this also catches a
                # fallback whose per-search record was overwritten.
                try:
                    verify_no_runtime_fallback(engines["nnue"], timeout=timeout)
                except Exception as error:
                    message = f"{case['id']} nnue: {type(error).__name__}: {error}"
                    report["blocking_errors"].append(message)
                    if isinstance(error, EvaluatorFallbackError):
                        report["evaluator_fallback"] = {"case": case["id"], "engine": "nnue",
                                                        "error": message}
            report["positions"].append(record)
            if report["evaluator_fallback"] is not None:
                report["blocking_errors"].append(
                    "NNUE runtime fallback: diagnostics are contaminated and the run was stopped")
                break
        if report["evaluator_fallback"] is not None:
            report["status"] = "contaminated"
        else:
            report["status"] = "passed" if not report["blocking_errors"] else "failed"
    except Exception as error:
        report["blocking_errors"].append(f"{type(error).__name__}: {error}")
    finally:
        for engine in engines.values():
            try:
                engine.quit()
            except Exception:
                pass
        fd, name = tempfile.mkstemp(prefix=f".{output.name}.", suffix=".stage", dir=output.parent)
        stage = Path(name)
        try:
            with open(fd, "w", encoding="utf-8", closefd=True) as stream:
                json.dump(report, stream, indent=2, sort_keys=True, allow_nan=False)
                stream.write("\n")
            publish_artifacts([(stage, output)])
        finally:
            stage.unlink(missing_ok=True)
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--classical-engine", type=Path, required=True)
    parser.add_argument("--teacher-engine", type=Path, required=True)
    parser.add_argument("--positions", type=Path, default=POSITIONS)
    parser.add_argument("--depth", type=int)
    parser.add_argument("--timeout-ms", type=int, default=30000)
    parser.add_argument("--output", type=Path, required=True)
    actual_argv = list(sys.argv[1:] if argv is None else argv)
    args = parser.parse_args(actual_argv)
    try:
        report = run_diagnostics(args.candidate, args.manifest, args.classical_engine,
                                 args.teacher_engine, args.output, depth=args.depth,
                                 timeout_ms=args.timeout_ms, positions=args.positions,
                                 invocation=actual_argv, invocation_source="captured")
    except (OSError, UnicodeError, ValueError) as error:
        print(f"NNUE diagnostics failed: {error}", file=sys.stderr)
        return 2
    print(f"{report['status']}: {args.output}")
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
