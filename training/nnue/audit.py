"""Reproducible NNUE checkpoint, feature, clipping, and gradient diagnosis."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path

import chess
import torch
import torch.nn.functional as F

from ..run_record import build_run_record
from ..artifacts import publish_artifacts, validate_artifact_paths
from .dataset import _board_from_record, read_dataset
from .features import feature_indices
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
        "training/artifacts.py",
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
    rows = sorted(read_dataset(path), key=lambda row: row.zobrist)[:size]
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


def _color_mirror(model, paths, limit=256):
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
        result[name] = {"count": len(deltas), "mean_abs_delta": sum(deltas)/len(deltas),
                        "max_abs_delta": max(deltas),
                        "target_mapping": "unchanged side-to-move normalized target under color swap and rank mirror"} if deltas else {"count": 0}
    return result


def _capture_pairs(model, labeled_jsonl: Path | None, limit=256):
    if labeled_jsonl is None:
        return {"count": 0, "reason": "no parent/descendant source supplied"}
    from .sample_positions import zobrist_key
    candidates, seen = [], set()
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
            candidates.append((identity["path_sha256"], parent, board, item, captures, identity))
    # Hash ordering makes selection independent of source file row order while the IDs
    # below make the selected paths directly auditable and reproducible.
    candidates.sort(key=lambda row: row[0])
    groups = {"capture": [], "quiet_move": [], "quiet_continuation": []}
    for candidate in candidates:
        _, parent, child, item, captures, identity = candidate
        category = "capture" if captures else ("quiet_continuation" if len(item["moves"]) > 1 else "quiet_move")
        if len(groups[category]) < limit:
            groups[category].append(candidate)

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
                teacher = item.get("teacher_score")
                teacher_cp = item.get("teacher_score_cp")
                teacher_response = None
                if isinstance(teacher, dict) and isinstance(teacher.get("value"), (int, float)):
                    teacher_cp = teacher["value"] if teacher.get("kind") == "cp" else teacher_cp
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
                        "teacher_response_parent_pov_cp": teacher_response,
                        "teacher_target_parent_pov": (float(item["target"]) * (-1 if odd_plies else 1)
                                                       if isinstance(item.get("target"), (int, float)) else None)}
                paths.append(path); deltas.append(delta); lengths[str(len(item["moves"]))] += 1
            reports[category] = {
                "count": len(paths),
                "available_candidates": sum(1 for row in candidates if (
                    ("capture" if row[4] else "quiet_continuation" if len(row[3]["moves"]) > 1 else "quiet_move") == category)),
                "selection_limit": limit,
                "selection": "ascending SHA-256 of canonical parent/child Zobrist and UCI path identity",
                "delta_definition": "child prediction aligned to parent side-to-move POV minus parent prediction",
                "move_path_lengths": dict(sorted(lengths.items())),
                "mean_static_delta_parent_pov": sum(deltas)/len(deltas) if deltas else None,
                "mean_abs_static_delta_parent_pov": sum(abs(x) for x in deltas)/len(deltas) if deltas else None,
                "min": min(deltas) if deltas else None, "max": max(deltas) if deltas else None,
                "paths": paths,
            }
    return {"source_sha256": _sha256(labeled_jsonl), "path_identity_definition":
            "SHA-256 of canonical parent/child Zobrist keys and ordered UCI moves",
            "capture_filter": "capture if any replayed legal move captures, including en passant",
            "categories": reports}


def audit_checkpoint(checkpoint: Path, datasets: dict[str, Path], train_path: Path,
                     *, probe_size: int = 128, pair_source: Path | None = None,
                     tolerances: dict[str, float] | None = None,
                     identity_inputs: dict[str, Path] | None = None,
                     invocation: tuple[str, ...] | None = None,
                     invocation_source: str = "reconstructed"):
    checkpoint = Path(checkpoint)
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
                  "tolerances": tolerances or {"color_mirror_runtime_units": 2.0}}
    input_paths = {"checkpoint": checkpoint, **datasets, "training_probe": train_path,
                   **(identity_inputs or {})}
    if pair_source is not None:
        input_paths["pair_source"] = pair_source
    run = build_run_record(tool="nnue-audit-v1", config={"probe_size": probe_size, "datasets": list(datasets),
                               "tolerances": tolerances or {"color_mirror_runtime_units": 2.0}},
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
            "color_mirror": _color_mirror(model, datasets),
            "capture_static_deltas": _capture_pairs(model, pair_source)}


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("train", type=Path)
    parser.add_argument("--validation", type=str, action="append", default=[], metavar="NAME=PATH")
    parser.add_argument("--probe-size", type=int, default=128)
    parser.add_argument("--pair-source", type=Path)
    parser.add_argument("--identity-input", type=str, action="append", default=[], metavar="NAME=PATH")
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
        report = audit_checkpoint(args.checkpoint, datasets, args.train,
                                  probe_size=args.probe_size, pair_source=args.pair_source,
                                  identity_inputs=identity_inputs, invocation=tuple(sys.argv if argv is None else argv),
                                  invocation_source="captured")
        validate_artifact_paths((args.checkpoint, *datasets.values(), args.train,
                                 *(identity_inputs.values()),
                                 *((args.pair_source,) if args.pair_source else ()),
                                 *_audit_code_paths()),
                                (args.output,))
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
