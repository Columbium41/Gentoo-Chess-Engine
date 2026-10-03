"""Old-vs-new equivalence for the S30-21 CPU data-path changes.

The ``_legacy_*`` helpers are verbatim copies of the pre-S30-21 data path:
board validation followed by a second board reconstruction, ``piece_map``
based features/material, and baseline predictors computed by two further
dataset passes. Every comparison below is exact equality.
"""

import hashlib
import json
import random
import re
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import chess

try:
    import torch
except ModuleNotFoundError:
    torch = None

from training.nnue.dataset import (PositionRecord, _board_from_record, read_dataset,
                                   read_validated_boards, write_dataset)
from training.nnue.features import board_pieces, feature_indices
from training.nnue.manifest import _castling_rights, _piece_bytes, prepare_dataset
from training.nnue.sample_positions import _phase, zobrist_key
from training.nnue.spec import feature_index, mirror_rank
from training.tests.test_features import FakeBoard, piece

if torch is not None:
    from training.nnue import train as train_module
    from training.nnue import validate as validate_module
    from training.nnue.model import NnueModel
    from training.nnue.train import train_model
    from training.nnue.validate import validate_model


def _legacy_board_from_record(record):
    board = chess.Board(None)
    for square, code in enumerate(record.board):
        if code > 12:
            raise ValueError(f"unsupported piece code: {code}")
        if code:
            color = code <= 6
            board.set_piece_at(square, chess.Piece((code - 1) % 6 + 1, color))
    board.turn = bool(record.side_to_move)
    rights = 0
    for enabled, square in zip(
        (1, 2, 4, 8), (chess.H1, chess.A1, chess.H8, chess.A8)
    ):
        if record.castling_rights & enabled:
            rights |= chess.BB_SQUARES[square]
    board.castling_rights = rights
    board.ep_square = None if record.en_passant_square == -1 else record.en_passant_square
    board.halfmove_clock = 0
    board.fullmove_number = max(1, record.ply // 2 + 1)
    return board


_BOARD_STATE = ("pawns", "knights", "bishops", "rooks", "queens", "kings", "occupied",
                "promoted", "turn", "castling_rights", "ep_square", "halfmove_clock",
                "fullmove_number", "move_stack", "chess960")


def _board_state(board):
    state = {name: getattr(board, name) for name in _BOARD_STATE}
    state["occupied_co"] = list(board.occupied_co)
    state["stack_depth"] = len(board._stack)
    state["fen"] = board.fen(en_passant="fen")
    state["status"] = board.status()
    state["piece_map"] = board.piece_map()
    return state


def _legacy_perspective_features(position, perspective_color):
    king_square = position.king(perspective_color)
    if king_square is None:
        side = "white" if perspective_color else "black"
        raise ValueError(f"position has no {side} king")
    if not 0 <= king_square < 64:
        raise ValueError(f"king square must be in [0, 63], got {king_square}")
    oriented_king = king_square if perspective_color else mirror_rank(king_square)
    indices = []
    for square, item in position.piece_map().items():
        piece_type = item.piece_type
        if piece_type == 6:
            continue
        if not 1 <= piece_type <= 5:
            raise ValueError(f"unsupported piece type {piece_type}")
        if not 0 <= square < 64:
            raise ValueError(f"piece square must be in [0, 63], got {square}")
        relative_color = 0 if bool(item.color) == perspective_color else 1
        oriented_square = square if perspective_color else mirror_rank(square)
        indices.append(feature_index(oriented_king, relative_color, piece_type - 1,
                                     oriented_square))
    indices.sort()
    return indices


def _legacy_feature_indices(position):
    return (_legacy_perspective_features(position, True),
            _legacy_perspective_features(position, False))


def _legacy_examples(path, batch_size):
    batch = []
    for record in read_dataset(path):
        board = _legacy_board_from_record(record)
        white, black = _legacy_feature_indices(board)
        material = sum((1, 3, 3, 5, 9)[item.piece_type - 1]
                       * (1 if item.color else -1)
                       for item in board.piece_map().values()
                       if item.piece_type != chess.KING)
        batch.append((white, black, bool(record.side_to_move), record.target,
                      str(record.source), _phase(board, record.ply), material))
        if len(batch) == batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


def _legacy_baseline_metrics(path, prediction, count):
    squared_error = absolute_error = bias = 0.0
    for record in read_dataset(path):
        error = prediction - record.target
        squared_error += error * error
        absolute_error += abs(error)
        bias += error
    return {"mse": squared_error / count, "mae": absolute_error / count,
            "bias": bias / count, "prediction": prediction}


def _random_boards(seed, games=24, max_plies=90):
    """Varied legal positions: castling, en passant, promotions, endgames."""
    rng = random.Random(seed)
    boards = []
    for _ in range(games):
        board = chess.Board()
        for _ in range(rng.randrange(1, max_plies)):
            moves = list(board.legal_moves)
            if not moves:
                break
            promotions = [move for move in moves if move.promotion]
            board.push(rng.choice(promotions or moves))
            boards.append(board.copy(stack=False))
    return boards


def _record(board, rng):
    return PositionRecord(
        zobrist=zobrist_key(board), board=_piece_bytes(board),
        side_to_move=int(board.turn), castling_rights=_castling_rights(board),
        en_passant_square=board.ep_square if board.ep_square is not None else -1,
        ply=board.ply(),  # float32 targets, exactly as stored in NND records
        target=struct.unpack("<f", struct.pack("<f", rng.choice(
            (0.0, rng.uniform(-1.0, 1.0)))))[0],
        source=rng.randrange(1, 4))


def _write_varied_dataset(path, seed=11):
    rng = random.Random(seed)
    seen, records = set(), []
    for board in _random_boards(seed):
        key = zobrist_key(board)
        if key not in seen:
            seen.add(key)
            records.append(_record(board, rng))
    write_dataset(path, records)
    return records


def _varied_training_fixture(root, seed=5, games=12):
    rng = random.Random(seed)
    positions, seen = [], set()
    for game in range(games):
        board = chess.Board()
        for _ in range(rng.randrange(8, 50)):
            moves = list(board.legal_moves)
            if not moves:
                break
            board.push(rng.choice(moves))
            key = zobrist_key(board)
            if key in seen:
                continue
            seen.add(key)
            positions.append({
                "game_id": f"g{game}", "fen": board.fen(en_passant="fen"),
                "ply": board.ply(), "zobrist": key, "source": 1 + game % 3,
                "phase": _phase(board, board.ply()),
                "target": round(rng.uniform(-1.0, 1.0), 4), "target_scale": 0.01})
    labels = root / "labels.jsonl"
    labels.write_text("".join(json.dumps(item) + "\n" for item in positions))
    contract = {"perspective": "side_to_move",
                "target_units": "normalized_evaluator_units", "target_scale": 0.01}
    provenance = root / "provenance.json"
    provenance.write_text(json.dumps({
        "output_sha256": hashlib.sha256(labels.read_bytes()).hexdigest(),
        "record_count": len(positions),
        "teacher": {"identity": {"name": "fixture"}, "score_contract": contract},
        "score_contract": contract}))
    train, validation, manifest = (root / name for name in
                                   ("train.nnd", "validation.nnd", "manifest.json"))
    prepare_dataset(labels, provenance, train, validation, manifest,
                    validation_fraction=0.25, seed=3)
    return train, validation, manifest


class FeatureEquivalenceTest(unittest.TestCase):
    def test_python_chess_features_and_pieces_match_legacy_piece_map(self):
        boards = _random_boards(3)
        self.assertGreater(len(boards), 500)
        for board in boards:
            self.assertEqual(feature_indices(board), _legacy_feature_indices(board))
            self.assertEqual(
                sorted(board_pieces(board)),
                sorted((square, item.piece_type, item.color)
                       for square, item in board.piece_map().items()))

    def test_protocol_boards_keep_legacy_results_and_errors(self):
        valid = FakeBoard([piece(4, True, 6), piece(60, False, 6),
                           piece(12, True, 1), piece(52, False, 5)])
        self.assertEqual(feature_indices(valid), _legacy_feature_indices(valid))
        for pieces in ([piece(60, False, 6)],
                       [piece(4, True, 6)],
                       [piece(4, True, 6), piece(60, False, 6), piece(12, True, 7)],
                       [piece(4, True, 6), piece(60, False, 6), piece(64, True, 1)],
                       [piece(64, True, 6), piece(60, False, 6)]):
            board = FakeBoard(pieces)
            with self.assertRaises(ValueError) as legacy:
                _legacy_feature_indices(board)
            with self.assertRaisesRegex(ValueError, f"^{re.escape(str(legacy.exception))}$"):
                feature_indices(board)


class DatasetEquivalenceTest(unittest.TestCase):
    def test_validated_boards_match_reconstruction_and_read_dataset(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "varied.nnd"
            written = _write_varied_dataset(path)
            pairs = list(read_validated_boards(path))
            self.assertEqual([record for record, _ in pairs], written)
            self.assertEqual(list(read_dataset(path)), written)
            for record, board in pairs:
                self.assertEqual(_board_state(board),
                                 _board_state(_legacy_board_from_record(record)))

    def test_board_reconstruction_matches_set_piece_at_for_arbitrary_bytes(self):
        rng = random.Random(17)
        for _ in range(2000):
            codes = bytes(rng.choice((0, 0, 0, rng.randrange(1, 13))) for _ in range(64))
            record = PositionRecord(
                zobrist=0, board=codes, side_to_move=rng.randrange(2),
                castling_rights=rng.randrange(16),
                en_passant_square=rng.choice((-1, rng.randrange(64))),
                ply=rng.randrange(400), target=0.0, source=0)
            new, old = _board_from_record(record), _legacy_board_from_record(record)
            self.assertEqual(_board_state(new), _board_state(old))
            self.assertEqual(new.is_valid(), old.is_valid())
            self.assertEqual(zobrist_key(new), zobrist_key(old))
            new.push(chess.Move.null())
            old.push(chess.Move.null())
            self.assertEqual(_board_state(new), _board_state(old))
            new.pop()
            old.pop()
            self.assertEqual(_board_state(new), _board_state(old))
        bad = PositionRecord(zobrist=0, board=bytes([13]) + bytes(63), side_to_move=0,
                             castling_rights=0, en_passant_square=-1, ply=0,
                             target=0.0, source=0)
        for builder in (_board_from_record, _legacy_board_from_record):
            with self.assertRaisesRegex(ValueError, "^unsupported piece code: 13$"):
                builder(bad)

    def test_validated_boards_are_not_shared_between_records(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "varied.nnd"
            _write_varied_dataset(path)
            boards = [board for _, board in read_validated_boards(path)]
            self.assertEqual(len({id(board) for board in boards}), len(boards))

    def test_examples_match_legacy_examples_for_every_batch_size(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "varied.nnd"
            _write_varied_dataset(path)
            for batch_size in (1, 7, 256):
                self.assertEqual(list(validate_module._examples(path, batch_size)),
                                 list(_legacy_examples(path, batch_size)))

    def test_corrupt_records_raise_the_same_error_through_both_readers(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "varied.nnd"
            _write_varied_dataset(path)
            data = bytearray(path.read_bytes())
            data[20 + 84 * 3] ^= 1  # first zobrist byte of the fourth record
            path.write_bytes(bytes(data))
            for reader in (read_dataset, read_validated_boards):
                with self.assertRaisesRegex(ValueError, "zobrist key does not match"):
                    list(reader(path))


@unittest.skipUnless(torch is not None, "PyTorch is not installed")
class ValidationAndTrainingEquivalenceTest(unittest.TestCase):
    def test_validation_metrics_and_baselines_match_legacy_passes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "varied.nnd"
            _write_varied_dataset(path)
            torch.manual_seed(2)
            model = NnueModel(accumulator_size=4, hidden_size=8)
            config = {"batch_size": 5}
            result = validate_model(path, model, config)
            reads = []
            original = validate_module.read_validated_boards

            def counting(dataset):
                reads.append(dataset)
                return original(dataset)

            with patch.object(validate_module, "_examples", _legacy_examples):
                legacy = validate_model(path, model, config)
            count = legacy["count"]
            mean_target = sum(record.target for record in read_dataset(path)) / count
            legacy["zero_baseline"] = _legacy_baseline_metrics(path, 0.0, count)
            legacy["constant_baseline"] = _legacy_baseline_metrics(path, mean_target, count)
            self.assertEqual(result, legacy)
            self.assertEqual(json.dumps(result, sort_keys=True),
                             json.dumps(legacy, sort_keys=True))
            with patch.object(validate_module, "read_validated_boards", counting):
                validate_model(path, model, config)
            self.assertEqual(len(reads), 1)  # no extra baseline passes

    def _train(self, root, name, *, legacy, **options):
        train, validation, manifest = (root / name for name in
                                       ("train.nnd", "validation.nnd", "manifest.json"))
        checkpoint = root / f"{name}.pt"
        patches = ([patch.object(train_module, "_examples", _legacy_examples),
                    patch.object(validate_module, "_examples", _legacy_examples)]
                   if legacy else [])
        for item in patches:
            item.start()
        try:
            report = train_model(train, validation, manifest, checkpoint,
                                 batch_size=7, seed=5, accumulator_size=4,
                                 hidden_size=8, allow_fixture=True, **options)
        finally:
            for item in patches:
                item.stop()
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        return report, saved

    def _assert_same_training(self, old, new):
        (old_report, old_saved), (new_report, new_saved) = old, new
        for key in ("history", "train", "validation", "epoch", "split_proof"):
            self.assertEqual(new_report[key], old_report[key], key)
        for key, value in old_saved["model_state_dict"].items():
            self.assertTrue(torch.equal(new_saved["model_state_dict"][key], value), key)
        old_optimizer = old_saved["optimizer_state_dict"]["state"]
        new_optimizer = new_saved["optimizer_state_dict"]["state"]
        for index, state in old_optimizer.items():
            for key, value in state.items():
                self.assertTrue(torch.equal(new_optimizer[index][key], value))
        self.assertEqual(new_saved["shuffle_rng_state"], old_saved["shuffle_rng_state"])
        self.assertTrue(torch.equal(new_saved["torch_rng_state"],
                                    old_saved["torch_rng_state"]))

    def test_training_updates_and_reports_match_legacy_data_path(self):
        for ordering in ("fixed", "shuffle"):
            with self.subTest(ordering=ordering), \
                    tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                _varied_training_fixture(root)
                options = {"epochs": 2, "ordering": ordering, "shuffle_buffer_size": 9}
                old = self._train(root, "old", legacy=True, **options)
                new = self._train(root, "new", legacy=False, **options)
                self._assert_same_training(old, new)

    def test_first_batch_predictions_and_gradients_match_legacy(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "varied.nnd"
            _write_varied_dataset(path)
            evidence = []
            for examples in (_legacy_examples, validate_module._examples):
                torch.manual_seed(9)
                model = NnueModel(accumulator_size=4, hidden_size=8)
                batch = next(examples(path, 16))
                targets = torch.tensor([example[3] for example in batch])
                predictions = validate_module._predictions(model, batch)
                loss = train_module._training_loss(
                    predictions, targets, decisive_threshold=0.25, decisive_weight=2.0)
                loss.backward()
                evidence.append((predictions.detach(),
                                 [parameter.grad.clone() for parameter in model.parameters()
                                  if parameter.grad is not None]))
            (old_predictions, old_grads), (new_predictions, new_grads) = evidence
            self.assertTrue(torch.equal(old_predictions, new_predictions))
            self.assertEqual(len(old_grads), len(new_grads))
            for old_grad, new_grad in zip(old_grads, new_grads):
                self.assertTrue(torch.equal(old_grad, new_grad))


if __name__ == "__main__":
    unittest.main()
