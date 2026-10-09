"""Evaluate a trained NNUE against a streamed binary position dataset."""

from __future__ import annotations

import math
from array import array
from collections import defaultdict
from pathlib import Path

import torch

from .dataset import read_validated_boards
from .features import board_pieces, feature_indices
from .model import NnueModel, model_from_config
from .sample_positions import _phase


METRIC_VERSION = 2
EVALUATION_GROUP_DEFINITIONS = {
    "source": "dataset source byte, rendered as decimal string",
    "phase": "sample_positions._phase opening/middlegame/endgame",
    "color": "side to move: white or black",
    "material": "side-to-move material balance; pawn=1, knight/bishop=3, rook=5, queen=9; equal, advantage/disadvantage one pawn, two or three, four plus",
    "target_magnitude": "zero; tiny (0,0.1); small [0.1,0.25); medium [0.25,0.5); large [0.5,1]",
    "joint": "material|target_magnitude|source|phase|color",
}
_SIGNS = ("negative", "zero", "positive")
_MATERIAL_VALUES = (0, 1, 3, 3, 5, 9, 0)  # indexed by python-chess piece type; king = 0


def _examples(path: Path, batch_size: int):
    batch = []
    # The board built while validating each record is reused here; at most one
    # batch of examples is resident.
    for record, board in read_validated_boards(path):
        pieces = board_pieces(board)
        white, black = feature_indices(board, pieces)
        material = sum(_MATERIAL_VALUES[piece_type] * (1 if color else -1)
                       for _, piece_type, color in pieces)
        batch.append((white, black, bool(record.side_to_move), record.target,
                      str(record.source), _phase(board, record.ply), material))
        if len(batch) == batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


def _predictions(model: NnueModel, batch):
    outputs = [None] * len(batch)
    for side in (True, False):
        indices = [i for i, example in enumerate(batch) if example[2] == side]
        if indices:
            values = model([batch[i][0] for i in indices],
                           [batch[i][1] for i in indices], side).flatten()
            for index, value in zip(indices, values):
                outputs[index] = value
    return torch.stack(outputs)


def _sign(value: float) -> str:
    return "positive" if value > 0 else "negative" if value < 0 else "zero"


def _magnitude(target: float) -> str:
    magnitude = abs(target)
    if magnitude == 0:
        return "zero"
    if magnitude < 0.1:
        return "tiny"
    if magnitude < 0.25:
        return "small"
    if magnitude < 0.5:
        return "medium"
    return "large"


def _material(material: int, white_to_move: bool) -> str:
    balance = material if white_to_move else -material
    if balance == 0:
        return "equal"
    direction = "advantage" if balance > 0 else "disadvantage"
    magnitude = abs(balance)
    bucket = "one_pawn" if magnitude == 1 else "two_or_three" if magnitude <= 3 else "four_plus"
    return f"{direction}_{bucket}"


class _Metrics:
    def __init__(self):
        self.count = 0
        self.squared_error = 0.0
        self.absolute_error = 0.0
        self.bias = 0.0
        self.absolute_prediction = 0.0
        self.absolute_target = 0.0
        self.target_sum = 0.0
        self.correct_sign = 0
        self.confusion = {actual: {predicted: 0 for predicted in _SIGNS}
                          for actual in _SIGNS}
        self.bins = defaultdict(lambda: [0, 0.0, 0.0])

    def add(self, prediction: float, target: float):
        if not math.isfinite(prediction) or not math.isfinite(target):
            raise ValueError("validation predictions and targets must be finite")
        error = prediction - target
        self.count += 1
        self.squared_error += error * error
        self.absolute_error += abs(error)
        self.bias += error
        self.absolute_prediction += abs(prediction)
        self.absolute_target += abs(target)
        self.target_sum += target
        actual, predicted = _sign(target), _sign(prediction)
        self.confusion[actual][predicted] += 1
        self.correct_sign += actual == predicted
        bucket = min(9, max(0, int((prediction + 1) * 5)))
        values = self.bins[bucket]
        values[0] += 1
        values[1] += prediction
        values[2] += target

    def result(self):
        if self.count == 0:
            raise ValueError("evaluation dataset is empty")
        calibration = sum(abs(predicted - target) for _, predicted, target
                          in self.bins.values()) / self.count
        class_metrics = {}
        for sign in _SIGNS:
            counts = self.confusion[sign]
            count = sum(counts.values())
            class_metrics[sign] = {
                "count": count,
                "recall": counts[sign] / count if count else 0.0,
                "predicted": {key: counts[key] for key in _SIGNS},
            }
        return {"count": self.count,
                "mse": self.squared_error / self.count,
                "mae": self.absolute_error / self.count,
                "bias": self.bias / self.count,
                "mean_abs_prediction": self.absolute_prediction / self.count,
                "mean_abs_target": self.absolute_target / self.count,
                "sign_accuracy": self.correct_sign / self.count,
                "calibration_error": calibration,
                "sign_confusion": self.confusion,
                "sign_classes": class_metrics}


def _baseline_metrics(targets, prediction: float, count: int) -> dict[str, float]:
    """Constant-predictor metrics over the targets collected in record order."""
    squared_error = absolute_error = bias = 0.0
    for target in targets:
        error = prediction - target
        squared_error += error * error
        absolute_error += abs(error)
        bias += error
    return {"mse": squared_error / count, "mae": absolute_error / count,
            "bias": bias / count, "prediction": prediction}


def validate_model(path: Path, model_or_state, config: dict, *, batch_size: int | None = None):
    """Return versioned prediction metrics and material/source/phase/color slices."""
    if batch_size is None:
        batch_size = config["batch_size"]
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if isinstance(model_or_state, NnueModel):
        model = model_or_state
    else:
        with torch.device("cpu"):
            model = model_from_config(config)
        model.load_state_dict(model_or_state)
    model = model.to(device="cpu", dtype=torch.float32)
    model.eval()

    def rows():
        with torch.no_grad():
            for batch in _examples(path, batch_size):
                predictions = _predictions(model, batch).tolist()
                for prediction, example in zip(predictions, batch):
                    target, source, phase, material = example[3:]
                    yield prediction, target, source, phase, example[2], material

    return metrics_report(rows())


def metrics_report(rows):
    """Build the versioned metric report from evaluated rows.

    Each row is ``(prediction, target, source, phase, white_to_move,
    white_material)``; ``source`` and ``phase`` are the group labels.
    """
    overall = _Metrics()
    groups = {name: defaultdict(_Metrics) for name in
              ("source", "phase", "color", "material", "target_magnitude", "joint")}
    # Dataset targets are float32, so this column holds them exactly in 4 bytes
    # each and replaces two further validated passes over the dataset.
    targets = array("f")
    for prediction, target, source, phase, white_to_move, material in rows:
        targets.append(target)
        if not math.isfinite(float(prediction)) or not math.isfinite(float(target)):
            raise ValueError("validation predictions and targets must be finite")
        overall.add(prediction, target)
        keys = {"source": source, "phase": phase,
                "color": "white" if white_to_move else "black",
                "material": _material(material, white_to_move),
                "target_magnitude": _magnitude(target)}
        keys["joint"] = "|".join(str(keys[name]) for name in
                                  ("material", "target_magnitude", "source",
                                   "phase", "color"))
        for name, key in keys.items():
            groups[name][key].add(prediction, target)
    result = overall.result()
    mean_target = overall.target_sum / overall.count
    return {"metric_version": METRIC_VERSION, **result,
            "zero_baseline": _baseline_metrics(targets, 0.0, overall.count),
            "constant_baseline": _baseline_metrics(targets, mean_target, overall.count),
            "by_source": {key: value.result() for key, value in sorted(groups["source"].items())},
            "by_phase": {key: value.result() for key, value in sorted(groups["phase"].items())},
            "by_color": {key: value.result() for key, value in sorted(groups["color"].items())},
            "by_material": {key: value.result() for key, value in sorted(groups["material"].items())},
            "by_target_magnitude": {key: value.result() for key, value
                                    in sorted(groups["target_magnitude"].items())},
            "by_joint": {key: value.result() for key, value
                         in sorted(groups["joint"].items())}}


__all__ = ["METRIC_VERSION", "metrics_report", "validate_model"]
