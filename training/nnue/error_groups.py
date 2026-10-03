"""Associate held-out NNUE prediction and ranking errors with training coverage.

For each held-out position this computes the squared error and sign error of
a checkpoint, the training-set frequency of every active HalfKP feature, the
king squares, source, phase, material, and target sign/magnitude. It reports
grouped distributions with 95% confidence intervals and a stratified
comparison that asks whether unseen/rare-feature occurrence explains error
beyond phase, material, and target magnitude. Optional parent/descendant
JSONL sources add sibling ranking errors. The report is diagnostic only.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import chess
import numpy as np
import torch

from ..artifacts import publish_artifacts, validate_artifact_paths
from ..run_record import build_run_record
from .dataset import read_validated_boards
from .features import board_pieces, feature_indices
from .model import NnueModel
from .sample_positions import _phase
from .spec import FEATURE_COUNT

REPORT_VERSION = 1
RARE_THRESHOLD = 10  # active feature seen in 1..9 training rows
Z95 = 1.959963984540054
_MATERIAL_VALUES = (0, 1, 3, 3, 5, 9, 0)
# Pre-declared decision rule for "a coverage gap clearly explains failure".
EXPLAINS_RULE = {
    "stratified_excess_ci_low_above": 0.0,
    "min_attributable_fraction_of_total_squared_error": 0.10,
    "model_gain_ci_high_below": 0.0,
    "description": "an exposure explains failure on a holdout only if the stratified excess "
                   "squared error has a 95% CI above zero AND exposed rows' stratified excess "
                   "accounts for at least 10% of the holdout's total squared error AND the "
                   "model's gain over a zero predictor (target^2 - squared error) is lower on "
                   "exposed rows (stratified 95% CI below zero); the last clause separates "
                   "model-specific error from exposed rows merely having larger targets",
}
STRATUM_DEFINITION = "phase|side-to-move material bucket|target magnitude bucket"


def load_checkpoint(path: Path):
    saved = torch.load(path, map_location="cpu", weights_only=False)
    config = saved.get("config", saved.get("metadata", {}).get("config"))
    if not isinstance(config, dict):
        raise ValueError("checkpoint is missing its training config")
    model = NnueModel(config["feature_count"], config["accumulator_size"], config["hidden_size"])
    model.load_state_dict(saved["model_state_dict"])
    model.eval()
    return model, config


def training_coverage(path: Path):
    """Per-perspective row counts for each feature and each oriented king square."""
    features = np.zeros((2, FEATURE_COUNT), dtype=np.int64)
    kings = np.zeros((2, 64), dtype=np.int64)
    rows = 0
    for _, board in read_validated_boards(path):
        for index, active in enumerate(feature_indices(board)):
            # HalfKP features are unique per perspective, so each row adds at most one.
            features[index, active] += 1
        kings[0, board.king(chess.WHITE)] += 1
        kings[1, board.king(chess.BLACK) ^ 56] += 1
        rows += 1
    if rows == 0:
        raise ValueError("training dataset is empty")
    return {"rows": rows, "features": features, "kings": kings}


def _sign(value: float) -> str:
    return "positive" if value > 0 else "negative" if value < 0 else "zero"


def _magnitude(target: float) -> str:
    value = abs(target)
    return ("zero" if value == 0 else "tiny" if value < 0.1 else "small" if value < 0.25
            else "medium" if value < 0.5 else "large")


def _material_bucket(balance: int) -> str:
    if balance == 0:
        return "equal"
    direction = "advantage" if balance > 0 else "disadvantage"
    size = abs(balance)
    return f"{direction}_{'one_pawn' if size == 1 else 'two_or_three' if size <= 3 else 'four_plus'}"


def _frequency_bucket(value) -> str:
    if value is None:
        return "no_features"
    if value == 0:
        return "0_unseen"
    if value < RARE_THRESHOLD:
        return f"1-{RARE_THRESHOLD - 1}"
    if value < 100:
        return f"{RARE_THRESHOLD}-99"
    if value < 1000:
        return "100-999"
    return "1000+"


def _count_bucket(value: int) -> str:
    return "0" if value == 0 else "1" if value == 1 else "2-3" if value <= 3 else "4+"


def _total_material_bucket(total: int) -> str:
    return "0-12" if total <= 12 else "13-30" if total <= 30 else "31-50" if total <= 50 else "51+"


def describe_position(board, coverage) -> dict:
    """Coverage and confounder attributes of ``board`` (prediction-independent)."""
    pieces = board_pieces(board)
    white, black = feature_indices(board, pieces)
    counts = np.concatenate((coverage["features"][0, white], coverage["features"][1, black]))
    white_material = sum(_MATERIAL_VALUES[t] for _, t, c in pieces if c)
    black_material = sum(_MATERIAL_VALUES[t] for _, t, c in pieces if not c)
    balance = white_material - black_material
    king_white, king_black = board.king(chess.WHITE), board.king(chess.BLACK) ^ 56
    return {
        "white": white, "black": black,
        "active_features": int(counts.size),
        "unseen_features": int((counts == 0).sum()),
        "rare_features": int(((counts > 0) & (counts < RARE_THRESHOLD)).sum()),
        "min_feature_frequency": int(counts.min()) if counts.size else None,
        "mean_log10_feature_frequency": float(np.log10(counts + 1).mean()) if counts.size else None,
        "king_square_white": chess.square_name(king_white),
        "king_square_black_oriented": chess.square_name(king_black),
        "king_square_train_rows_min": int(min(coverage["kings"][0, king_white],
                                              coverage["kings"][1, king_black])),
        "material_balance_stm": balance if board.turn else -balance,
        "total_material": white_material + black_material,
    }


def _predict(model, batch):
    out = [0.0] * len(batch)
    with torch.no_grad():
        for side in (True, False):
            index = [i for i, item in enumerate(batch) if item["side"] == side]
            if index:
                values = model([batch[i]["white"] for i in index],
                               [batch[i]["black"] for i in index], side).flatten().tolist()
                for i, value in zip(index, values):
                    out[i] = float(value)
    return out


def _finish(item, prediction):
    target = item["target"]
    if not math.isfinite(prediction) or not math.isfinite(target):
        raise ValueError("predictions and targets must be finite")
    item.pop("white"), item.pop("black")
    item["prediction"] = prediction
    item["squared_error"] = (prediction - target) ** 2
    item["sign_error"] = int(_sign(prediction) != _sign(target))
    item["target_energy"] = target * target
    item["model_gain"] = item["target_energy"] - item["squared_error"]
    return item


def position_errors(model, path: Path, coverage, *, batch_size: int = 512):
    """Per-position error rows for an NND holdout."""
    rows, batch = [], []
    for record, board in read_validated_boards(path):
        item = describe_position(board, coverage)
        item.update(side=bool(record.side_to_move), target=float(record.target),
                    source=str(record.source), phase=_phase(board, record.ply), zobrist=record.zobrist)
        batch.append(item)
        if len(batch) == batch_size:
            rows.extend(map(_finish, batch, _predict(model, batch)))
            batch = []
    if batch:
        rows.extend(map(_finish, batch, _predict(model, batch)))
    if not rows:
        raise ValueError(f"holdout is empty: {path}")
    return rows


def group_keys(row) -> dict:
    return {
        "unseen_features": _count_bucket(row["unseen_features"]),
        "rare_features": _count_bucket(row["rare_features"]),
        "min_feature_frequency": _frequency_bucket(row["min_feature_frequency"]),
        "mean_log10_feature_frequency": (
            "no_features" if row["mean_log10_feature_frequency"] is None else
            f"{min(4, int(row['mean_log10_feature_frequency']))}"),
        "king_square_white": row["king_square_white"],
        "king_square_black_oriented": row["king_square_black_oriented"],
        "king_square_train_rows_min": _frequency_bucket(row["king_square_train_rows_min"]),
        "source": row["source"],
        "phase": row["phase"],
        "material_balance_stm": _material_bucket(row["material_balance_stm"]),
        "total_material": _total_material_bucket(row["total_material"]),
        "target_sign": _sign(row["target"]),
        "target_magnitude": _magnitude(row["target"]),
        "side_to_move": "white" if row["side"] else "black",
    }


def stratum(row) -> str:
    return f"{row['phase']}|{_material_bucket(row['material_balance_stm'])}|{_magnitude(row['target'])}"


def wilson(successes: int, count: int):
    if count == 0:
        return [None, None]
    p = successes / count
    denominator = 1 + Z95 * Z95 / count
    centre = (p + Z95 * Z95 / (2 * count)) / denominator
    half = Z95 * math.sqrt(p * (1 - p) / count + Z95 * Z95 / (4 * count * count)) / denominator
    return [max(0.0, centre - half), min(1.0, centre + half)]


def _mean_ci(values):
    n = len(values)
    mean = sum(values) / n
    if n < 2:
        return mean, [None, None], 0.0
    variance = sum((v - mean) ** 2 for v in values) / (n - 1)
    half = Z95 * math.sqrt(variance / n)
    return mean, [mean - half, mean + half], variance


def summarize(rows) -> dict:
    mse, mse_ci, _ = _mean_ci([r["squared_error"] for r in rows])
    errors = sum(r["sign_error"] for r in rows)
    return {"count": len(rows), "mse": mse, "mse_ci95": mse_ci,
            "sign_error_rate": errors / len(rows), "sign_error_ci95": wilson(errors, len(rows)),
            "mean_abs_target": sum(abs(r["target"]) for r in rows) / len(rows),
            "mean_abs_prediction": sum(abs(r["prediction"]) for r in rows) / len(rows),
            "skill_vs_zero_predictor": _skill(rows),
            "share_of_total_squared_error": None}


def _skill(rows):
    energy = sum(r["target"] ** 2 for r in rows)
    return 1 - sum(r["squared_error"] for r in rows) / energy if energy else None


def grouped(rows) -> dict:
    buckets = defaultdict(lambda: defaultdict(list))
    for row in rows:
        for name, key in group_keys(row).items():
            buckets[name][key].append(row)
    total = sum(r["squared_error"] for r in rows) or 1.0
    result = {}
    for name, groups in buckets.items():
        result[name] = {}
        for key in sorted(groups):
            summary = summarize(groups[key])
            summary["share_of_total_squared_error"] = sum(r["squared_error"] for r in groups[key]) / total
            result[name][key] = summary
    return result


def stratified_excess(rows, exposed, *, value="squared_error", stratum_of=stratum) -> dict:
    """Exposed-minus-unexposed mean ``value`` within strata, weighted by exposed counts.

    Strata lacking either arm are excluded and reported; the variance uses
    per-arm sample variances (Welch) and the estimate targets the exposed rows.
    """
    strata = defaultdict(lambda: ([], []))
    for row in rows:
        strata[stratum_of(row)][0 if exposed(row) else 1].append(row[value])
    estimate = variance = 0.0
    used = covered = uncovered = 0
    weights = []
    for exposed_values, other_values in strata.values():
        if not exposed_values:
            continue
        if len(exposed_values) < 2 or len(other_values) < 2:
            uncovered += len(exposed_values)
            continue
        e_mean, _, e_var = _mean_ci(exposed_values)
        o_mean, _, o_var = _mean_ci(other_values)
        weights.append((len(exposed_values), e_mean - o_mean,
                        e_var / len(exposed_values) + o_var / len(other_values)))
        covered += len(exposed_values)
        used += 1
    exposed_all = [row[value] for row in rows if exposed(row)]
    other_all = [row[value] for row in rows if not exposed(row)]
    raw = (sum(exposed_all) / len(exposed_all) - sum(other_all) / len(other_all)
           if exposed_all and other_all else None)
    result = {"exposed_rows": len(exposed_all), "unexposed_rows": len(other_all),
              "raw_difference": raw, "strata_used": used, "exposed_rows_covered": covered,
              "exposed_rows_uncovered": uncovered, "stratified_difference": None,
              "stratified_ci95": [None, None]}
    if covered:
        for count, difference, var in weights:
            w = count / covered
            estimate += w * difference
            variance += w * w * var
        half = Z95 * math.sqrt(variance)
        result.update(stratified_difference=estimate, stratified_ci95=[estimate - half, estimate + half])
    return result


EXPOSURES = {
    "any_unseen_feature": lambda r: r["unseen_features"] > 0,
    "any_rare_or_unseen_feature": lambda r: r["unseen_features"] + r["rare_features"] > 0,
    "rare_king_square_lt100": lambda r: r["king_square_train_rows_min"] < 100,
}


def stratum_without_target(row) -> str:
    """Sensitivity strata that do not condition on the label."""
    return (f"{row['phase']}|{_material_bucket(row['material_balance_stm'])}|"
            f"{_total_material_bucket(row['total_material'])}")


def coverage_tests(rows, stratum_of=stratum) -> dict:
    total = sum(r["squared_error"] for r in rows)
    results = {}
    for name, exposed in EXPOSURES.items():
        squared = stratified_excess(rows, exposed, stratum_of=stratum_of)
        sign = stratified_excess(rows, exposed, value="sign_error", stratum_of=stratum_of)
        attributable = (squared["stratified_difference"] * squared["exposed_rows_covered"] / total
                        if squared["stratified_difference"] is not None and total else None)
        energy = stratified_excess(rows, exposed, value="target_energy", stratum_of=stratum_of)
        gain = stratified_excess(rows, exposed, value="model_gain", stratum_of=stratum_of)
        low = squared["stratified_ci95"][0]
        gain_high = gain["stratified_ci95"][1]
        results[name] = {
            "squared_error": squared, "sign_error": sign,
            "target_energy": energy, "model_gain_over_zero_predictor": gain,
            "attributable_fraction_of_total_squared_error": attributable,
            "explains_failure": bool(
                low is not None and low > EXPLAINS_RULE["stratified_excess_ci_low_above"]
                and attributable is not None
                and attributable >= EXPLAINS_RULE["min_attributable_fraction_of_total_squared_error"]
                and gain_high is not None and gain_high < EXPLAINS_RULE["model_gain_ci_high_below"]),
        }
    return results


def sibling_ranking(model, labeled_jsonl: Path, coverage) -> dict:
    """Discordant sibling pairs: same parent, same continuation length, different targets.

    Siblings share the side to move, so the network's child predictions and the
    stored teacher targets are compared directly in that side-to-move view.
    """
    children = defaultdict(list)
    with Path(labeled_jsonl).open(encoding="utf-8") as source:
        for line in source:
            item = json.loads(line)
            if "parent_fen" not in item or not item.get("moves") or "target" not in item:
                continue
            board = chess.Board(item["fen"])
            info = describe_position(board, coverage)
            prediction = _predict(model, [{"side": board.turn, "white": info["white"],
                                           "black": info["black"]}])[0]
            children[(item["parent_zobrist"], len(item["moves"]))].append(
                {"target": float(item["target"]), "prediction": prediction,
                 "unseen": info["unseen_features"], "rare": info["rare_features"],
                 "phase": item.get("phase", _phase(board, item.get("ply", 0))),
                 "material_balance_stm": info["material_balance_stm"]})
    pairs = []
    for (_, length), siblings in children.items():
        for i in range(len(siblings)):
            for j in range(i + 1, len(siblings)):
                a, b = siblings[i], siblings[j]
                if a["target"] == b["target"]:
                    continue
                discordant = (a["prediction"] - b["prediction"]) * (a["target"] - b["target"]) <= 0
                pairs.append({"discordant": int(discordant), "length": length, "phase": a["phase"],
                              "unseen": a["unseen"] + b["unseen"],
                              "rare_or_unseen": a["unseen"] + b["unseen"] + a["rare"] + b["rare"],
                              "target_gap": abs(a["target"] - b["target"])})
    if not pairs:
        return {"pairs": 0}

    def rate(selected):
        errors = sum(p["discordant"] for p in selected)
        return {"count": len(selected), "discordant_rate": errors / len(selected) if selected else None,
                "discordant_ci95": wilson(errors, len(selected))}

    gap = lambda p: "gap<0.25" if p["target_gap"] < 0.25 else "gap<0.5" if p["target_gap"] < 0.5 else "gap>=0.5"
    groups = {"overall": rate(pairs)}
    for label, key in (("unseen_in_pair", lambda p: "yes" if p["unseen"] else "no"),
                       ("rare_or_unseen_in_pair", lambda p: "yes" if p["rare_or_unseen"] else "no"),
                       ("continuation_length", lambda p: str(p["length"])),
                       ("phase", lambda p: p["phase"]), ("target_gap", gap)):
        split = defaultdict(list)
        for pair in pairs:
            split[key(pair)].append(pair)
        groups[label] = {name: rate(split[name]) for name in sorted(split)}
    strata = lambda p: f"{p['phase']}|{p['length']}|{gap(p)}"
    rows = [{"value": p["discordant"], **p} for p in pairs]
    groups["stratified_unseen_excess"] = stratified_excess(
        rows, lambda p: p["unseen"] > 0, value="discordant", stratum_of=strata)
    groups["stratified_rare_or_unseen_excess"] = stratified_excess(
        rows, lambda p: p["rare_or_unseen"] > 0, value="discordant", stratum_of=strata)
    groups["stratum_definition"] = "parent phase|continuation length|target gap bucket"
    return {"pairs": len(pairs), "parents": len({k[0] for k in children}), "groups": groups}


def _sha256(path: Path) -> str:
    import hashlib
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def analyze(checkpoint: Path, train: Path, holdouts: dict, *, ranking_sources: dict | None = None,
            invocation=None) -> dict:
    model, config = load_checkpoint(checkpoint)
    coverage = training_coverage(train)
    features = coverage["features"]
    report = {
        "report_version": REPORT_VERSION,
        "scope": "diagnostic association only; not a strength or promotion result",
        "definitions": {
            "squared_error": "(prediction - target)^2 in normalized side-to-move units",
            "sign_error": "sign(prediction) != sign(target), zero is its own sign (validate.py contract)",
            "feature_frequency": "training rows activating a feature in that perspective",
            "rare": f"feature frequency in 1..{RARE_THRESHOLD - 1}",
            "min_feature_frequency": "minimum frequency over all active features of both perspectives",
            "king_square_train_rows_min": "min over perspectives of training rows with that oriented king square",
            "stratum": STRATUM_DEFINITION,
            "label_free_stratum": "phase|side-to-move material bucket|total material bucket",
            "ci":"95%: normal mean CI for MSE, Wilson for rates",
            "explains_rule": EXPLAINS_RULE,
        },
        "training_coverage": {
            "rows": coverage["rows"],
            "active_features": {"white": int((features[0] > 0).sum()), "black": int((features[1] > 0).sum())},
            "rare_features": {"white": int(((features[0] > 0) & (features[0] < RARE_THRESHOLD)).sum()),
                              "black": int(((features[1] > 0) & (features[1] < RARE_THRESHOLD)).sum())},
            "active_king_squares": {"white": int((coverage["kings"][0] > 0).sum()),
                                    "black": int((coverage["kings"][1] > 0).sum())},
        },
        "holdouts": {}, "ranking": {},
    }
    for name, path in holdouts.items():
        rows = position_errors(model, Path(path), coverage)
        report["holdouts"][name] = {"overall": summarize(rows), "groups": grouped(rows),
                                    "coverage_tests": coverage_tests(rows),
                                    "coverage_tests_label_free_strata": coverage_tests(
                                        rows, stratum_without_target)}
    for name, path in (ranking_sources or {}).items():
        report["ranking"][name] = sibling_ranking(model, Path(path), coverage)
    inputs = {"checkpoint": Path(checkpoint), "train": Path(train),
              **{f"holdout_{k}": Path(v) for k, v in holdouts.items()},
              **{f"ranking_{k}": Path(v) for k, v in (ranking_sources or {}).items()}}
    root = Path(__file__).resolve().parents[2]
    code = [root / p for p in ("training/nnue/error_groups.py", "training/nnue/dataset.py",
                               "training/nnue/features.py", "training/nnue/model.py",
                               "training/nnue/sample_positions.py")]
    report["run_record"] = build_run_record(
        tool="nnue-error-groups-v1", config={"rare_threshold": RARE_THRESHOLD, "model_config": config,
                                             "explains_rule": EXPLAINS_RULE},
        invocation=invocation or ("analyze", str(checkpoint)), input_paths=inputs, code_paths=code)
    return report


def _pairs(items, flag):
    result = {}
    for item in items:
        name, sep, path = item.partition("=")
        if not sep or not name or name in result:
            raise ValueError(f"{flag} must be unique NAME=PATH")
        result[name] = Path(path)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("train", type=Path)
    parser.add_argument("--holdout", action="append", default=[], metavar="NAME=PATH", required=True)
    parser.add_argument("--ranking-source", action="append", default=[], metavar="NAME=JSONL")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        holdouts = _pairs(args.holdout, "--holdout")
        ranking = _pairs(args.ranking_source, "--ranking-source")
        if args.output.exists():
            raise ValueError(f"refusing to overwrite existing report: {args.output}")
        validate_artifact_paths([args.checkpoint, args.train, *holdouts.values(), *ranking.values()],
                                (args.output,))
        report = analyze(args.checkpoint, args.train, holdouts, ranking_sources=ranking,
                         invocation=tuple(sys.argv if argv is None else argv))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        fd, name = tempfile.mkstemp(prefix=f".{args.output.name}.", dir=args.output.parent)
        os.close(fd)
        temporary = Path(name)
        try:
            temporary.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
            publish_artifacts(((temporary, args.output),))
        finally:
            temporary.unlink(missing_ok=True)
    except (OSError, ValueError, KeyError) as error:
        print(f"error-group analysis failed: {error}", file=sys.stderr)
        return 1
    print(f"error-group report: {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
