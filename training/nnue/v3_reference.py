"""Exact integer reference evaluator for NNUE v3 files (``docs/nnue-v3-format.md`` §5).

``V3Reference(path).evaluate(boards, side_to_move)`` takes packed boards
(``(rows, 64)`` uint8 codes, as in the packed ``board`` column) and returns
``(out, runtime)``: ``out`` is the int64 network output (``y * 8128``),
``runtime`` the float32 ``out / 8128.0f * output_scale``. All integer steps
use NumPy int32/int64 with arithmetic shifts, so ``out`` must equal the C++
runtime bit for bit.

Command line:

- ``eval NETWORK FENS_FILE`` prints ``out<TAB>runtime`` (``%.9g``) per FEN line,
  the same output as the C++ ``nnue_v3_eval`` helper;
- ``random NETWORK SEED L N`` writes a seeded random valid v3 network.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from .features_v3 import halfka_bags
from .format_v3 import OUTPUT_DIVISOR, read_v3, write_random_v3
from .model_v3 import FC0_OUTPUTS

CHUNK_ROWS = 2048


def board_from_fen(fen: str) -> tuple[np.ndarray, bool]:
    """Packed board codes and side to move (True = white) from a FEN."""
    import chess
    board = chess.Board(fen)
    codes = np.zeros(64, dtype=np.uint8)
    for square, piece in board.piece_map().items():
        codes[square] = piece.piece_type + (0 if piece.color else 6)
    return codes, bool(board.turn)


def boards_from_fens(fens) -> tuple[np.ndarray, np.ndarray]:
    pairs = [board_from_fen(fen) for fen in fens]
    if not pairs:
        return np.zeros((0, 64), dtype=np.uint8), np.zeros(0, dtype=bool)
    return (np.stack([codes for codes, _ in pairs]),
            np.array([turn for _, turn in pairs], dtype=bool))


class V3Reference:
    """A loaded v3 network evaluated with the exact integer arithmetic."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.header, network = read_v3(self.path)
        self.width = self.header.accumulator_size
        self.buckets = self.header.output_buckets
        self.output_scale = np.float32(self.header.output_scale)
        self.ft_bias = network["ft_bias"].astype(np.int32)
        self.ft_weight = network["ft_weight"]
        self.fc0_bias = network["fc0_bias"].astype(np.int64)
        self.fc0_weight = network["fc0_weight"].astype(np.int64)
        self.fc1_bias = network["fc1_bias"].astype(np.int64)
        self.fc1_weight = network["fc1_weight"].astype(np.int64)
        self.fc2_bias = network["fc2_bias"].astype(np.int64)
        self.fc2_weight = network["fc2_weight"].astype(np.int64)

    def accumulators(self, indices, offsets) -> np.ndarray:
        """int32 accumulators ``ft_bias + sum ft_weight[f]`` per bag (asserted int16)."""
        rows = self.ft_weight[indices].astype(np.int32)
        accumulated = np.add.reduceat(rows, offsets, axis=0) + self.ft_bias
        if accumulated.size and (accumulated.min() < -32768 or accumulated.max() > 32767):
            raise ValueError("v3 accumulator overflows int16")
        return accumulated

    def _pairwise(self, accumulated) -> np.ndarray:
        half = self.width // 2
        clipped = np.clip(accumulated, 0, 127).astype(np.int64)
        return (clipped[:, :half] * clipped[:, half:]) >> 7

    def _stack(self, x, bucket: int) -> np.ndarray:
        h = self.fc0_bias[bucket] + x @ self.fc0_weight[bucket].T
        skip = h[:, FC0_OUTPUTS - 1]
        h = h[:, :FC0_OUTPUTS - 1]
        squared = np.minimum(np.maximum(h, 0), 8128) ** 2 >> 19
        clipped = np.clip(h >> 6, 0, 127)
        z = np.concatenate((squared, clipped), axis=1)
        g = np.clip((self.fc1_bias[bucket] + z @ self.fc1_weight[bucket].T) >> 6, 0, 127)
        out = self.fc2_bias[bucket, 0] + g @ self.fc2_weight[bucket, 0] + skip
        if out.size and (np.abs(h).max(initial=0) >= 2 ** 31 or np.abs(out).max() >= 2 ** 31):
            raise ValueError("v3 dense value overflows int32")
        return out

    def evaluate(self, boards, side_to_move) -> tuple[np.ndarray, np.ndarray]:
        """Return ``(out int64, runtime float32)`` for packed boards."""
        boards = np.asarray(boards, dtype=np.uint8).reshape(-1, 64)
        side_to_move = np.asarray(side_to_move, dtype=bool).reshape(-1)
        if len(side_to_move) != len(boards):
            raise ValueError("boards and side_to_move disagree on the row count")
        out = np.zeros(len(boards), dtype=np.int64)
        for start in range(0, len(boards), CHUNK_ROWS):
            chunk = boards[start:start + CHUNK_ROWS]
            stm = side_to_move[start:start + CHUNK_ROWS].reshape(-1, 1)
            white, black, offsets = halfka_bags(chunk)
            white_u = self._pairwise(self.accumulators(white, offsets))
            black_u = self._pairwise(self.accumulators(black, offsets))
            x = np.concatenate((np.where(stm, white_u, black_u),
                                np.where(stm, black_u, white_u)), axis=1)
            non_king = (chunk != 0).sum(axis=1) - 2
            buckets = np.minimum(self.buckets - 1, (non_king + 1) * self.buckets // 32)
            values = np.zeros(len(chunk), dtype=np.int64)
            for bucket in np.unique(buckets):
                rows = buckets == bucket
                values[rows] = self._stack(x[rows], int(bucket))
            out[start:start + len(chunk)] = values
        runtime = out.astype(np.float32) / np.float32(OUTPUT_DIVISOR) * self.output_scale
        return out, runtime.astype(np.float32)

    def evaluate_fens(self, fens) -> tuple[np.ndarray, np.ndarray]:
        return self.evaluate(*boards_from_fens(fens))


def format_lines(out, runtime) -> list[str]:
    """``out<TAB>runtime`` lines, runtime as C ``%.9g`` of the float32 value."""
    return [f"{int(value)}\t{float(score):.9g}" for value, score in zip(out, runtime)]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    evaluate = commands.add_parser("eval", help="print out<TAB>runtime per FEN line")
    evaluate.add_argument("network", type=Path)
    evaluate.add_argument("fens", type=Path)
    random = commands.add_parser("random", help="write a seeded random valid v3 network")
    random.add_argument("network", type=Path)
    random.add_argument("seed", type=int)
    random.add_argument("accumulator_size", type=int)
    random.add_argument("buckets", type=int)
    random.add_argument("--output-scale", type=float, default=100.0)
    args = parser.parse_args(argv)
    try:
        if args.command == "random":
            write_random_v3(args.network, args.seed, args.accumulator_size, args.buckets,
                            output_scale=args.output_scale)
            return 0
        fens = [line.strip() for line in args.fens.read_text(encoding="utf-8").splitlines()
                if line.strip()]
        out, runtime = V3Reference(args.network).evaluate_fens(fens)
    except (OSError, ValueError) as error:
        print(f"v3 reference failed: {error}", file=sys.stderr)
        return 1
    lines = format_lines(out, runtime)
    if lines:
        print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["V3Reference", "board_from_fen", "boards_from_fens", "format_lines"]
