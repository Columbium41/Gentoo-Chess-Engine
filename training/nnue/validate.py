"""Evaluate a trained NNUE against a streamed binary position dataset."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import chess
import torch

from .dataset import read_dataset
from .features import feature_indices
from .model import NnueModel
from .sample_positions import _phase


def _examples(path: Path, batch_size: int):
    batch = []
    for record in read_dataset(path):
        board = chess.Board(None)
        for square, code in enumerate(record.board):
            if code:
                if code > 12:
                    raise ValueError("dataset board contains an invalid piece")
                board.set_piece_at(square, chess.Piece(code if code <= 6 else code - 6,
                                                        code <= 6))
        white, black = feature_indices(board)
        batch.append((white, black, bool(record.side_to_move),
                      record.target, str(record.source), _phase(board, record.ply)))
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


class _Metrics:
    def __init__(self):
        self.count = 0
        self.squared_error = 0.0
        self.correct_sign = 0
        self.bins = defaultdict(lambda: [0, 0.0, 0.0])

    def add(self, prediction: float, target: float):
        self.count += 1
        self.squared_error += (prediction - target) ** 2
        self.correct_sign += ((prediction > 0) - (prediction < 0)
                              == (target > 0) - (target < 0))
        bucket = min(9, max(0, int((prediction + 1) * 5)))
        values = self.bins[bucket]
        values[0] += 1
        values[1] += prediction
        values[2] += target

    def result(self):
        if self.count == 0:
            raise ValueError("evaluation dataset is empty")
        calibration = sum(abs(predicted - target) for count, predicted, target
                          in self.bins.values()) / self.count
        return {"count": self.count,
                "mse": self.squared_error / self.count,
                "sign_accuracy": self.correct_sign / self.count,
                "calibration_error": calibration}


def validate_model(path: Path, model_or_state, config: dict, *, batch_size: int | None = None):
    """Return overall and source/phase metrics; targets are side-to-move scores."""
    if batch_size is None:
        batch_size = config["batch_size"]
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if isinstance(model_or_state, NnueModel):
        model = model_or_state
    else:
        with torch.device("cpu"):
            model = NnueModel(config["feature_count"], config["accumulator_size"],
                              config["hidden_size"])
        model.load_state_dict(model_or_state)
    model = model.to(device="cpu", dtype=torch.float32)
    model.eval()
    overall = _Metrics()
    sources = defaultdict(_Metrics)
    phases = defaultdict(_Metrics)
    with torch.no_grad():
        for batch in _examples(path, batch_size):
            predictions = _predictions(model, batch).tolist()
            for prediction, example in zip(predictions, batch):
                target, source, phase = example[3:]
                overall.add(prediction, target)
                sources[source].add(prediction, target)
                phases[phase].add(prediction, target)
    return {**overall.result(),
            "by_source": {key: value.result() for key, value in sorted(sources.items())},
            "by_phase": {key: value.result() for key, value in sorted(phases.items())}}


__all__ = ["validate_model"]
