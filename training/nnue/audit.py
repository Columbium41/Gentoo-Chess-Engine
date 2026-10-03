"""Reproducible NNUE checkpoint, feature, clipping, and gradient diagnosis."""

from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import math
import sys
from collections import Counter
from pathlib import Path

import chess
import torch
import torch.nn.functional as F

from ..run_record import build_run_record
from ..artifacts import publish_artifacts, transitive_provenance_paths, validate_artifact_paths
from .dataset import _board_from_record, read_dataset
from .features import feature_indices
from .mirror_augment import (DEFAULT_MIRROR_TOLERANCE_RUNTIME_UNITS, mirror_delta_summary,
                             output_scale_from_config)
from .model import NnueModel
from .train import _sha256
from .validate import _examples, _material, _predictions, _sign, validate_model


def _audit_code_paths():
    root = Path(__file__).resolve().parents[2]
    return tuple(root / relative for relative in (
        "training/nnue/audit.py", "training/nnue/dataset.py", "training/nnue/manifest.py",
        "training/nnue/model.py", "training/nnue/validate.py", "training/nnue/features.py",
        "training/nnue/sample_positions.py", "training/nnue/spec.py", "training/nnue/train.py",
        "training/teacher.py", "training/label_with_teacher.py", "training/run_record.py",
        "training/artifacts.py", "training/nnue/mirror_augment.py",
    ))


def _checkpoint(path: Path):
    saved = torch.load(path, map_location="cpu", weights_only=False)
    metadata = saved.get("metadata", {})
    config = saved.get("config", metadata.get("config"))
    if not isinstance(config, dict):
        raise ValueError("checkpoint is missing its training config")
    model = NnueModel(config["feature_count"], config["accumulator_size"], config["hidden_size"])
    model.load_state_dict(saved["model_state_dict"])
    model.eval()
    return model, config, saved


def audit_input_paths(checkpoint: Path, datasets, train_path: Path, *, identity_inputs=(),
                      pair_source: Path | None = None, teacher_engine: Path | None = None):
    """Direct plus transitive (checkpoint metadata, manifests, membership, sources) inputs."""
    checkpoint = Path(checkpoint)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    metadata = saved.get("metadata", {}) if isinstance(saved, dict) else {}
    direct = [checkpoint, *datasets, Path(train_path), *identity_inputs,
              *((Path(pair_source),) if pair_source else ()),
              *((Path(teacher_engine),) if teacher_engine else ()), *_audit_code_paths()]
    documents = [(metadata, checkpoint.parent)] if isinstance(metadata, dict) else []
    return [*direct, *transitive_provenance_paths(
        [path for path in direct if Path(path).suffix.lower() == ".json"], documents=documents)]


def _feature_audit(path: Path, train_features=None):
    active = [set(), set()]
    kings = [set(), set()]
    targets, material_counts = Counter(), Counter()
    count = 0
    for record in read_dataset(path):
        board = _board_from_record(record)
        white, black = feature_indices(board)
        for i, features in enumerate((white, black)):
            active[i].update(features)
            kings[i].update(feature // 640 for feature in features)
        count += 1
        targets[_sign(record.target)] += 1
        material_counts[f"{_material(_material_balance(board), bool(record.side_to_move))}|{_sign(record.target)}"] += 1
    result = {"records": count, "active_features": {"white": len(active[0]), "black": len(active[1])},
              "active_king_squares": {"white": len(kings[0]), "black": len(kings[1])},
              "target_sign_counts": dict(sorted(targets.items())),
              "material_sign_counts": dict(sorted(material_counts.items()))}
    if train_features is not None:
        result["unseen_holdout_features"] = {
            name: len(active[index] - train_features[0][index])
            for index, name in enumerate(("white", "black"))
        }
        result["unseen_holdout_king_squares"] = {
            name: len(kings[index] - train_features[1][index])
            for index, name in enumerate(("white", "black"))
        }
    return result, active, kings


def _material_balance(board):
    values = (1, 3, 3, 5, 9)
    return sum(values[p.piece_type - 1] * (1 if p.color else -1)
               for p in board.piece_map().values() if p.piece_type != chess.KING)


def _probe(path: Path, size: int):
    rows = heapq.nsmallest(size, read_dataset(path), key=lambda row: row.zobrist)
    if not rows:
        raise ValueError("gradient probe dataset is empty")
    return rows


def _clipping_and_gradients(model, rows, *, decisive_threshold=0.25, decisive_weight=2.0):
    snapshots = []
    with torch.no_grad():
        for row in rows:
            board = _board_from_record(row)
            white_features, black_features = feature_indices(board)
            white = model.white_transformer.weight[white_features].sum(0) + model.white_bias
            black = model.black_transformer.weight[black_features].sum(0) + model.black_bias
            first, second = (white, black) if row.side_to_move else (black, white)
            first, second = model._clipped_relu(first), model._clipped_relu(second)
            linear1 = F.linear(torch.cat((first, second)), model.linear1.weight, model.linear1.bias)
            linear2 = F.linear(model._clipped_relu(linear1), model.linear2.weight, model.linear2.bias)
            snapshots.append((white, black, linear1, linear2))
    names = ("white_accumulator", "black_accumulator", "dense1", "dense2")
    clipping = {}
    for index, name in enumerate(names):
        values = torch.stack([item[index] for item in snapshots])
        clipping[name] = {"at_or_below_zero": float((values <= 0).float().mean()),
                          "at_or_above_one": float((values >= 1).float().mean()),
                          "strictly_inside": float(((values > 0) & (values < 1)).float().mean()),
                          "dead_channels_on_probe": int((values > 0).any(0).logical_not().sum())}

    def gradients(weighted):
        model.zero_grad(set_to_none=True)
        for row in rows:
            board = _board_from_record(row)
            white, black = feature_indices(board)
            prediction = model([white], [black], bool(row.side_to_move)).reshape(())
            factor = decisive_weight if weighted and abs(row.target) >= decisive_threshold else 1.0
            (((prediction - row.target) ** 2) * (factor / len(rows))).backward()
        result = {}
        for name, parameter in model.named_parameters():
            grad = parameter.grad
            if grad is None:
                result[name] = {"mean_abs": 0.0, "max_abs": 0.0, "nonzero_fraction": 0.0}
            else:
                absolute = grad.detach().abs()
                result[name] = {"mean_abs": float(absolute.mean()), "max_abs": float(absolute.max()),
                                "nonzero_fraction": float((absolute > 0).float().mean())}
        model.zero_grad(set_to_none=True)
        return result
    return clipping, {"training_objective": gradients(True), "unweighted_probe_mse": gradients(False)}


def _initial_model(config):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(config.get("seed", 0)))
        model = NnueModel(config["feature_count"], config["accumulator_size"],
                          config["hidden_size"])
    model.eval()
    return model


def _prediction_distribution(model, path: Path):
    groups = {}
    with torch.no_grad():
        for batch in _examples(path, 512):
            predictions = _predictions(model, batch).tolist()
            for prediction, example in zip(predictions, batch):
                target, material_value, side = example[3], example[6], example[2]
                material = _material(material_value, side)
                for key in (f"target_sign={_sign(target)}", f"material={material}",
                            f"material={material}|target_sign={_sign(target)}"):
                    groups.setdefault(key, []).append(float(prediction))
    return {key: _distribution(values) for key, values in sorted(groups.items())}


def _distribution(values):
    values = sorted(values)
    def q(fraction):
        return values[min(len(values)-1, int((len(values)-1)*fraction))]
    return {"count": len(values), "mean": sum(values)/len(values),
            "mean_abs": sum(abs(x) for x in values)/len(values),
            "q05": q(.05), "q25": q(.25), "median": q(.5), "q75": q(.75), "q95": q(.95),
            "min": values[0], "max": values[-1]}


def _color_mirror(model, paths, limit=256, *, output_scale=None,
                  tolerance_runtime=DEFAULT_MIRROR_TOLERANCE_RUNTIME_UNITS):
    """Color-swap/rank-mirror |delta| in normalized and runtime units, with the tolerance applied."""
    result = {}
    for name, path in paths.items():
        deltas = []
        for record in read_dataset(path):
            board = _board_from_record(record)
            mirrored = board.mirror()
            left, right = feature_indices(board), feature_indices(mirrored)
            with torch.no_grad():
                p = float(model([left[0]], [left[1]], board.turn).item())
                q = float(model([right[0]], [right[1]], mirrored.turn).item())
            deltas.append(abs(p - q))
            if len(deltas) >= limit:
                break
        result[name] = mirror_delta_summary(deltas, output_scale, tolerance_runtime)
    return result


UTILITY_TOLERANCE_CP = 50
TEACHER_UTILITY_VERSION = 1


def _direction(value) -> int:
    return (value > 0) - (value < 0)


def _check_teacher_score(label, board, score, depth):
    """Require an exact declared-depth (or terminal depth-0) score in the label contract."""
    from ..teacher import MATE_SCORE_CP, normalise_score
    terminal = chess.Board(board.fen()).is_game_over(claim_draw=True)  # teacher sees FEN only
    if score.depth != (0 if terminal else depth):
        raise ValueError(f"{label} teacher score depth {score.depth} does not match "
                         f"declared depth {depth} (terminal={terminal})")
    if score.kind == "cp":
        expected = normalise_score(score.score_cp)
    elif score.kind == "mate" and abs(score.score_cp) == MATE_SCORE_CP:
        expected = 1.0 if score.score_cp > 0 else -1.0
    else:
        raise ValueError(f"{label} teacher score has an unknown contract: {score.kind}")
    if not math.isclose(score.target, expected, rel_tol=0.0, abs_tol=1e-12):
        raise ValueError(f"{label} teacher target does not follow the label score contract")


def _aligned_score(score, flip):
    """One teacher score in the parent side-to-move perspective (flip = +1 or -1)."""
    view = {"kind": score.kind, "score_cp": flip * score.score_cp, "target": flip * score.target,
            "depth": score.depth}
    if score.kind == "mate":
        # score_cp carries the winner even for UCI `mate 0`, whose sign cannot flip.
        view["mate_winner"] = "parent_side" if view["score_cp"] > 0 else "opponent"
        view["mate_distance_moves"] = abs(score.value)
    return view


def _terminal_outcome(board, parent_turn):
    outcome = chess.Board(board.fen()).outcome(claim_draw=True)
    if outcome is None:
        return None
    result = ("draw" if outcome.winner is None else
              "parent_side_wins" if outcome.winner == parent_turn else "parent_side_loses")
    return {"result": result, "termination": outcome.termination.name.lower()}


def _teacher_path_fields(parent, child, moves, parent_score, child_score, depth, tolerance_cp):
    same_side = child.turn == parent.turn
    if same_side != (len(moves) % 2 == 0):
        raise ValueError("continuation side to move disagrees with its odd/even ply count")
    _check_teacher_score("parent", parent, parent_score, depth)
    _check_teacher_score("child", child, child_score, depth)
    parent_view = _aligned_score(parent_score, 1)
    child_view = _aligned_score(child_score, 1 if same_side else -1)
    utility_cp = child_view["score_cp"] - parent_view["score_cp"]
    verdict = ("improves" if utility_cp > tolerance_cp else
               "rejects" if utility_cp < -tolerance_cp else "preserves")
    return {"teacher_parent_parent_pov": parent_view,
            "teacher_child_parent_pov": child_view,
            "teacher_child_sign_flipped": not same_side,
            "teacher_utility_cp": utility_cp,
            "teacher_utility_involves_mate": "mate" in (parent_score.kind, child_score.kind),
            "teacher_utility_target": child_view["target"] - parent_view["target"],
            "teacher_verdict": verdict,
            "child_terminal": _terminal_outcome(child, parent.turn),
            "parent_terminal": _terminal_outcome(parent, parent.turn)}


def _recapture(moves, start):
    board, previous = start.copy(), None
    for uci in moves:
        move = chess.Move.from_uci(uci)
        capture = board.is_capture(move)
        if capture and previous is not None and move.to_square == previous:
            return True
        previous = move.to_square if capture else None
        board.push(move)
    return False


def _historical_material_direction(paths):
    """The Sep-29 material-direction statistic: descriptive only, not tactical correctness."""
    nonzero = [p for p in paths if p["material_delta_parent_pov"] != 0]
    agree = sum(_direction(p["static_delta_parent_pov"]) == _direction(p["material_delta_parent_pov"])
                for p in nonzero)
    return {"definition": "fraction of nonzero net-material paths whose static delta sign equals "
                          "the parent-POV material delta sign",
            "interpretation": "descriptive material response; not tactical correctness or teacher utility",
            "nonzero_material_paths": len(nonzero), "agreeing": agree,
            "fraction": agree / len(nonzero) if nonzero else None}


def _pearson(xs, ys):
    if len(xs) < 2:
        return None
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    sxx = sum((x - mx) ** 2 for x in xs); syy = sum((y - my) ** 2 for y in ys)
    return sxy / math.sqrt(sxx * syy) if sxx > 0 and syy > 0 else None


def _teacher_summary(paths, tolerance_cp):
    """Teacher utility, material change, and network response reported side by side."""
    def mean(values):
        values = list(values)
        return sum(values) / len(values) if values else None

    def fraction(agree, total):
        return {"paths": total, "agreeing": agree, "fraction": agree / total if total else None}

    net = [p["static_delta_parent_pov"] for p in paths]
    utility = [p["teacher_utility_target"] for p in paths]
    decisive = [p for p in paths if abs(p["teacher_utility_cp"]) > tolerance_cp]
    material = [p for p in paths if p["material_delta_parent_pov"] != 0]
    conflicts = [p for p in decisive if p["material_delta_parent_pov"] != 0 and
                 _direction(p["teacher_utility_cp"]) != _direction(p["material_delta_parent_pov"])]
    return {
        "count": len(paths),
        "teacher_verdicts": dict(sorted(Counter(p["teacher_verdict"] for p in paths).items())),
        "material_classes": dict(sorted(Counter(p["material_class"] for p in paths).items())),
        "mean_teacher_utility_cp_excluding_mate": mean(
            p["teacher_utility_cp"] for p in paths if not p["teacher_utility_involves_mate"]),
        "mate_involved_paths": sum(p["teacher_utility_involves_mate"] for p in paths),
        "mean_teacher_utility_target": mean(utility),
        "mean_material_delta_parent_pov": mean(p["material_delta_parent_pov"] for p in paths),
        "mean_static_delta_parent_pov": mean(net),
        "network_direction_vs_teacher_utility": fraction(
            sum(_direction(p["static_delta_parent_pov"]) == _direction(p["teacher_utility_cp"])
                for p in decisive), len(decisive)),
        "network_direction_vs_material": fraction(
            sum(_direction(p["static_delta_parent_pov"]) == _direction(p["material_delta_parent_pov"])
                for p in material), len(material)),
        "teacher_material_conflicts": {
            "paths": len(conflicts),
            "network_follows_teacher": sum(_direction(p["static_delta_parent_pov"]) ==
                                           _direction(p["teacher_utility_cp"]) for p in conflicts),
            "network_follows_material": sum(_direction(p["static_delta_parent_pov"]) ==
                                            _direction(p["material_delta_parent_pov"]) for p in conflicts),
        },
        "pearson_static_delta_vs_teacher_utility_target": _pearson(net, utility),
        "mean_abs_static_delta_minus_teacher_utility_target": mean(
            abs(a - b) for a, b in zip(net, utility)),
    }


def _capture_outcomes(paths, tolerance_cp):
    groups = {
        "beneficial_material_gains": lambda p: p["material_class"] == "gain" and p["teacher_verdict"] != "rejects",
        "teacher_rejected_material_gains": lambda p: p["material_class"] == "gain" and p["teacher_verdict"] == "rejects",
        "teacher_endorsed_sacrifices": lambda p: p["material_class"] == "loss" and p["teacher_verdict"] != "rejects",
        "teacher_rejected_sacrifices": lambda p: p["material_class"] == "loss" and p["teacher_verdict"] == "rejects",
        "even_material": lambda p: p["material_class"] == "even",
        "recaptures": lambda p: p["recapture"],
        "terminal_children": lambda p: p["child_terminal"] is not None,
    }
    return {name: _teacher_summary([p for p in paths if keep(p)], tolerance_cp)
            for name, keep in groups.items()}


def _capture_pairs(model, labeled_jsonl: Path | None, limit=256, *, teacher=None,
                   teacher_depth: int | None = None, utility_tolerance_cp: int = UTILITY_TOLERANCE_CP):
    if labeled_jsonl is None:
        return {"count": 0, "reason": "no parent/descendant source supplied"}
    if teacher is not None and (isinstance(teacher_depth, bool) or not isinstance(teacher_depth, int)
                                or teacher_depth < 1):
        raise ValueError("teacher utility requires a positive integer teacher depth")
    from .sample_positions import zobrist_key
    seen = set()  # duplicate-key validation: scales with distinct input rows
    kept = {"capture": [], "quiet_move": [], "quiet_continuation": []}  # bounded max-heaps
    available = Counter()
    with labeled_jsonl.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, 1):
            item = json.loads(line)
            if "parent_fen" not in item or not item.get("moves"):
                continue
            board = chess.Board(item["parent_fen"])
            parent = board.copy()
            if zobrist_key(parent) != item.get("parent_zobrist"):
                raise ValueError("parent-child source has a mismatched parent Zobrist key")
            captures = []
            for move in item["moves"]:
                parsed = chess.Move.from_uci(move)
                if parsed not in board.legal_moves:
                    raise ValueError(f"illegal parent-child continuation at line {line_number}: {move}")
                if board.is_capture(parsed):
                    captures.append(move)
                board.push(parsed)
            if zobrist_key(board) != item.get("zobrist") or board.fen(en_passant="fen") != item.get("fen"):
                raise ValueError("parent-child source moves do not reproduce the labeled child")
            key = (item["parent_zobrist"], item["zobrist"])
            if key in seen:
                continue
            seen.add(key)
            identity = {"parent_zobrist": int(item["parent_zobrist"]),
                        "child_zobrist": int(item["zobrist"]),
                        "moves": list(item["moves"])}
            identity["path_sha256"] = hashlib.sha256(
                json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest()
            category = "capture" if captures else ("quiet_continuation" if len(item["moves"]) > 1 else "quiet_move")
            available[category] += 1
            # Only the `limit` smallest hashes per category keep boards alive. Hash
            # ordering makes selection independent of source row order; line number
            # only breaks (practically impossible) hash ties like the old stable sort.
            entry = (-int(identity["path_sha256"], 16), -line_number,
                     (identity["path_sha256"], parent, board, item, captures, identity))
            heap = kept[category]
            if len(heap) < limit:
                heapq.heappush(heap, entry)
            elif limit > 0 and entry > heap[0]:
                heapq.heapreplace(heap, entry)
    groups = {category: [entry[2] for entry in sorted(heap, reverse=True)]
              for category, heap in kept.items()}

    target_scales = {item.get("target_scale") for selected in groups.values()
                     for _, _, _, item, _, _ in selected}
    if teacher is not None and len(target_scales) > 1:
        raise ValueError("selected labels mix target scales; teacher contracts are not comparable")
    teacher_cache, stored_comparison = {}, Counter()

    def teacher_score(board):
        fen = board.fen()
        if fen not in teacher_cache:
            teacher_cache[fen] = teacher.score(fen, teacher_depth)
        return teacher_cache[fen]

    reports = {}
    with torch.no_grad():
        for category, selected in groups.items():
            paths = []
            deltas = []
            lengths = Counter()
            for _, parent, child, item, captures, identity in selected:
                pw, pb = feature_indices(parent); cw, cb = feature_indices(child)
                parent_score = float(model([pw], [pb], parent.turn).item())
                child_score = float(model([cw], [cb], child.turn).item())
                odd_plies = len(item["moves"]) % 2 == 1
                child_parent_pov = -child_score if odd_plies else child_score
                delta = child_parent_pov - parent_score
                delta_material_white = _material_balance(child) - _material_balance(parent)
                delta_material_parent_pov = delta_material_white if parent.turn else -delta_material_white
                stored = item.get("teacher_score")
                teacher_cp = item.get("teacher_score_cp")
                teacher_response = None
                if isinstance(stored, dict) and isinstance(stored.get("value"), (int, float)):
                    teacher_cp = stored["value"] if stored.get("kind") == "cp" else teacher_cp
                if isinstance(teacher_cp, (int, float)):
                    teacher_response = float(teacher_cp) * (-1 if odd_plies else 1)
                path = {**identity, "move_count": len(item["moves"]),
                        "capture_plies": captures,
                        "parent_prediction_parent_pov": parent_score,
                        "child_prediction_side_to_move_pov": child_score,
                        "child_prediction_parent_pov": child_parent_pov,
                        "static_delta_parent_pov": delta,
                        "material_delta_white_pov": delta_material_white,
                        "material_delta_parent_pov": delta_material_parent_pov,
                        "material_class": ("gain" if delta_material_parent_pov > 0 else
                                           "loss" if delta_material_parent_pov < 0 else "even"),
                        "recapture": _recapture(item["moves"], parent),
                        "teacher_response_parent_pov_cp": teacher_response,
                        "teacher_target_parent_pov": (float(item["target"]) * (-1 if odd_plies else 1)
                                                       if isinstance(item.get("target"), (int, float)) else None)}
                if teacher is not None:
                    fresh_child = teacher_score(child)
                    path.update(_teacher_path_fields(parent, child, item["moves"], teacher_score(parent),
                                                     fresh_child, teacher_depth, utility_tolerance_cp))
                    if isinstance(item.get("teacher_score_cp"), (int, float)):
                        stored_comparison["stored_child_labels"] += 1
                        stored_comparison["stored_depth_matches_declared"] += (
                            item.get("teacher_depth") == fresh_child.depth)
                        stored_comparison["stored_score_cp_matches_fresh"] += (
                            item["teacher_score_cp"] == fresh_child.score_cp)
                paths.append(path); deltas.append(delta); lengths[str(len(item["moves"]))] += 1
            reports[category] = {
                "count": len(paths),
                "available_candidates": available[category],
                "selection_limit": limit,
                "selection": "ascending SHA-256 of canonical parent/child Zobrist and UCI path identity",
                "delta_definition": "child prediction aligned to parent side-to-move POV minus parent prediction",
                "move_path_lengths": dict(sorted(lengths.items())),
                "mean_static_delta_parent_pov": sum(deltas)/len(deltas) if deltas else None,
                "mean_abs_static_delta_parent_pov": sum(abs(x) for x in deltas)/len(deltas) if deltas else None,
                "min": min(deltas) if deltas else None, "max": max(deltas) if deltas else None,
                "historical_material_direction": _historical_material_direction(paths),
                "paths": paths,
            }
            if teacher is not None:
                reports[category]["teacher_utility"] = _teacher_summary(paths, utility_tolerance_cp)
                if category == "capture":
                    reports[category]["capture_outcomes"] = _capture_outcomes(paths, utility_tolerance_cp)
    result = {"source_sha256": _sha256(labeled_jsonl), "path_identity_definition":
              "SHA-256 of canonical parent/child Zobrist keys and ordered UCI moves",
              "capture_filter": "capture if any replayed legal move captures, including en passant",
              "categories": reports}
    if teacher is None:
        result["teacher_utility"] = {"status": "not_run", "reason": "no teacher engine supplied"}
        return result
    from ..label_with_teacher import _teacher_manifest
    from ..teacher import score_contract
    identity = teacher.identity() if hasattr(teacher, "identity") else {}
    (scale,) = target_scales or {None}
    result["teacher_utility"] = {
        "status": "run", "version": TEACHER_UTILITY_VERSION,
        "teacher": _teacher_manifest(identity),
        "config": {"depth": teacher_depth, "utility_tolerance_cp": utility_tolerance_cp,
                   "same_teacher_process_and_options_for_parent_and_child": True,
                   "position_input": "FEN only (no move history); ucinewgame before each search",
                   "cache": "one search per distinct FEN within this audit"},
        "score_contract": score_contract(float(scale) if isinstance(scale, (int, float)) else 1.0),
        "searches": len(teacher_cache),
        "alignment": "parent score is parent side-to-move POV; child score is negated after odd "
                     "plies and kept after even plies (verified against side to move)",
        "utility_definition": "aligned child teacher score minus parent teacher score; path utility "
                              "for the parent side, including any opponent reply in the path",
        "verdicts": {"improves": f"utility > +{utility_tolerance_cp} cp",
                     "preserves": f"|utility| <= {utility_tolerance_cp} cp",
                     "rejects": f"utility < -{utility_tolerance_cp} cp"},
        "mate_contract": "mate scores use +/-mate_score_cp and target +/-1; cp utility means exclude "
                         "mate-involved paths, normalized target utility includes them",
        "network_agreement_definition": "sign(static delta) equals sign(teacher utility) on paths "
                                        "with |utility| above tolerance",
        "stored_child_label_comparison": dict(sorted(stored_comparison.items())),
    }
    return result


def audit_checkpoint(checkpoint: Path, datasets: dict[str, Path], train_path: Path,
                     *, probe_size: int = 128, pair_source: Path | None = None,
                     tolerances: dict[str, float] | None = None,
                     identity_inputs: dict[str, Path] | None = None,
                     invocation: tuple[str, ...] | None = None,
                     invocation_source: str = "reconstructed",
                     teacher_engine: Path | None = None, teacher_depth: int | None = None,
                     teacher_timeout: float = 30.0, teacher_hash_mb: int = 16,
                     utility_tolerance_cp: int = UTILITY_TOLERANCE_CP):
    checkpoint = Path(checkpoint)
    if teacher_engine is not None and pair_source is None:
        raise ValueError("teacher utility requires --pair-source capture paths")
    if teacher_engine is not None and (isinstance(teacher_depth, bool) or not isinstance(teacher_depth, int)
                                       or teacher_depth < 1):
        raise ValueError("teacher utility requires a positive integer --teacher-depth")
    if isinstance(utility_tolerance_cp, bool) or not isinstance(utility_tolerance_cp, int) \
            or utility_tolerance_cp < 0:
        raise ValueError("utility tolerance must be a non-negative integer centipawn count")
    datasets = {name: Path(path) for name, path in datasets.items()}
    train_path = Path(train_path)
    model, config, saved = _checkpoint(checkpoint)
    # Per-perspective sets are required to report unseen held-out coverage accurately.
    train_feature_report, train_sets, train_king_sets = _feature_audit(train_path)

    reports = {}
    for name, path in datasets.items():
        metrics = validate_model(path, model, config)
        if path.resolve() == train_path.resolve():
            feature = train_feature_report
        else:
            feature, _, _ = _feature_audit(path, (train_sets, train_king_sets))
        reports[name] = {"sha256": _sha256(path), "metrics": metrics,
                         "features": feature, "prediction_distribution": _prediction_distribution(model, path)}
    probe = _probe(train_path, probe_size)
    threshold = float(config.get("decisive_threshold", 0.25))
    weight = float(config.get("decisive_weight", 1.0))
    clipping, gradients = _clipping_and_gradients(
        model, probe, decisive_threshold=threshold, decisive_weight=weight)
    initial_clipping, initial_gradients = _clipping_and_gradients(
        _initial_model(config), probe, decisive_threshold=threshold, decisive_weight=weight)
    code_paths = _audit_code_paths()
    code_identity = {str(path.relative_to(Path(__file__).resolve().parents[2])): _sha256(path)
                     for path in code_paths}
    identities = {"checkpoint": {"path": str(checkpoint.resolve()), "sha256": _sha256(checkpoint)},
                  "datasets": {name: {"path": str(path.resolve()), "sha256": _sha256(path)}
                               for name, path in {**datasets, "training_probe": train_path}.items()},
                  "probe_zobrist_ids": [record.zobrist for record in probe],
                  "probe_size_requested": probe_size, "config": config,
                  "code_sha256": code_identity,
                  "tolerances": tolerances or {"color_mirror_runtime_units": DEFAULT_MIRROR_TOLERANCE_RUNTIME_UNITS}}
    input_paths = {"checkpoint": checkpoint, **datasets, "training_probe": train_path,
                   **(identity_inputs or {})}
    if pair_source is not None:
        input_paths["pair_source"] = pair_source
    teacher_config = None
    if teacher_engine is not None:
        input_paths["teacher_engine"] = Path(teacher_engine)
        teacher_config = {"depth": teacher_depth, "timeout_seconds": teacher_timeout,
                          "hash_mb": teacher_hash_mb, "threads": 1, "multipv": 1,
                          "utility_tolerance_cp": utility_tolerance_cp}
    if teacher_engine is None:
        captures = _capture_pairs(model, pair_source)
    else:
        from ..teacher import UciTeacher
        with UciTeacher(teacher_engine, timeout=teacher_timeout, hash_mb=teacher_hash_mb) as teacher:
            captures = _capture_pairs(model, pair_source, teacher=teacher, teacher_depth=teacher_depth,
                                      utility_tolerance_cp=utility_tolerance_cp)
    run = build_run_record(tool="nnue-audit-v1", config={"probe_size": probe_size, "datasets": list(datasets),
                               "tolerances": tolerances or {"color_mirror_runtime_units": DEFAULT_MIRROR_TOLERANCE_RUNTIME_UNITS},
                               "capture_teacher": teacher_config},
                           invocation=invocation or ("audit_checkpoint", str(checkpoint), str(train_path),
                                                     *(f"{name}={path}" for name, path in datasets.items())),
                           invocation_source=invocation_source,
                           input_paths=input_paths, code_paths=code_paths)
    return {"audit_version": 1, "metric_version": 2, "identities": identities,
            "run_record": run, "validation": reports,
            "training_probe": {"probe_ids": [record.zobrist for record in probe],
                               "records": len(probe),
                               "selection": "lowest Zobrist keys from training NND only",
                               "activation_path": "HalfKP embedding sums plus bias -> clipped accumulator -> side-to-move concat -> dense1 -> clipped dense1 -> dense2 -> clipped dense2",
                               "gradient_objectives": {"training_objective": {
                                   "name": "mean squared error with configured decisive weight",
                                   "decisive_threshold": threshold, "decisive_weight": weight},
                                   "unweighted_probe_mse": "mean squared error"},
                               "selected_checkpoint": {"clipping": clipping, "gradients": gradients},
                               "seeded_initial_model": {"clipping": initial_clipping,
                                                         "gradients": initial_gradients}},
            "color_mirror": _color_mirror(
                model, datasets, output_scale=output_scale_from_config(config),
                tolerance_runtime=(tolerances or {}).get(
                    "color_mirror_runtime_units", DEFAULT_MIRROR_TOLERANCE_RUNTIME_UNITS)),
            "capture_static_deltas": captures}


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("train", type=Path)
    parser.add_argument("--validation", type=str, action="append", default=[], metavar="NAME=PATH")
    parser.add_argument("--probe-size", type=int, default=128)
    parser.add_argument("--pair-source", type=Path)
    parser.add_argument("--identity-input", type=str, action="append", default=[], metavar="NAME=PATH")
    parser.add_argument("--teacher-engine", type=Path,
                        help="UCI teacher for paired parent/child capture-path utility")
    parser.add_argument("--teacher-depth", type=int)
    parser.add_argument("--teacher-timeout", type=float, default=30.0)
    parser.add_argument("--teacher-hash-mb", type=int, default=16)
    parser.add_argument("--utility-tolerance-cp", type=int, default=UTILITY_TOLERANCE_CP)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main(argv=None):
    args = _parser().parse_args(argv)
    try:
        datasets = {"train": args.train}
        for item in args.validation:
            name, separator, path = item.partition("=")
            if not separator or not name or name == "train":
                raise ValueError("--validation must be NAME=PATH with NAME other than train")
            datasets[name] = Path(path)
        identity_inputs = {}
        for item in args.identity_input:
            name, separator, path = item.partition("=")
            if not separator or not name or name in identity_inputs:
                raise ValueError("--identity-input must be unique NAME=PATH")
            identity_inputs[name] = Path(path)
        validate_artifact_paths(
            audit_input_paths(args.checkpoint, datasets.values(), args.train,
                              identity_inputs=identity_inputs.values(), pair_source=args.pair_source,
                              teacher_engine=args.teacher_engine),
            (args.output,))
        report = audit_checkpoint(args.checkpoint, datasets, args.train,
                                  probe_size=args.probe_size, pair_source=args.pair_source,
                                  identity_inputs=identity_inputs, invocation=tuple(sys.argv if argv is None else argv),
                                  invocation_source="captured", teacher_engine=args.teacher_engine,
                                  teacher_depth=args.teacher_depth, teacher_timeout=args.teacher_timeout,
                                  teacher_hash_mb=args.teacher_hash_mb,
                                  utility_tolerance_cp=args.utility_tolerance_cp)
        temporary = _temp_output(args.output)
        try:
            temporary.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
            publish_artifacts(((temporary, args.output),))
        finally:
            temporary.unlink(missing_ok=True)
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        print(f"NNUE audit failed: {error}", file=sys.stderr)
        return 1
    print(f"audit report: {args.output}")
    return 0


def _temp_output(path: Path):
    import os
    import tempfile
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(descriptor)
    return Path(name)


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["audit_checkpoint", "main"]
