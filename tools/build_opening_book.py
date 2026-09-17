#!/usr/bin/env python3
"""Build a version-1 FEN-keyed opening book from PGN main lines."""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from collections import Counter
from pathlib import Path


def require_dependencies():
    if sys.version_info < (3, 11):
        raise RuntimeError("Python 3.11 or newer is required")
    try:
        import chess
        import chess.pgn
    except ImportError as error:
        raise RuntimeError("python-chess is required (pip install python-chess)") from error
    return chess


def normalized_fen(board) -> str:
    return " ".join(board.fen(en_passant="fen").split()[:4])


def collect_counts(input_path: Path, max_plies: int):
    chess = require_dependencies()
    counts: Counter[tuple[str, str]] = Counter()
    with input_path.open(encoding="utf-8") as input_file:
        game_number = 0
        while (game := chess.pgn.read_game(input_file)) is not None:
            game_number += 1
            if game.errors:
                raise ValueError(f"game {game_number} could not be parsed: {game.errors[0]}")

            board = game.board()
            try:
                for ply, move in enumerate(game.mainline_moves()):
                    if ply >= max_plies:
                        break
                    if move not in board.legal_moves:
                        raise ValueError("main line contains an illegal move")
                    counts[(normalized_fen(board), board.uci(move))] += 1
                    board.push(move)
            except ValueError as error:
                raise ValueError(f"game {game_number}: {error}") from error
    return counts


def write_book(output_path: Path, counts, min_weight: int) -> None:
    temporary_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=output_path.parent,
            prefix=f".{output_path.name}.", suffix=".tmp", delete=False,
        ) as output_file:
            temporary_name = output_file.name
            output_file.write("# chess-engine-book-v1\n")
            for (fen, move), count in sorted(counts.items()):
                if count >= min_weight:
                    output_file.write(f"{fen}; {move}; {min(count, 65535)}\n")
        os.replace(temporary_name, output_path)
        temporary_name = None
    finally:
        if temporary_name is not None:
            Path(temporary_name).unlink(missing_ok=True)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert PGN main lines to a chess-engine opening book.")
    parser.add_argument("input", type=Path, metavar="INPUT.pgn")
    parser.add_argument("output", type=Path, metavar="OUTPUT.book")
    parser.add_argument("--max-plies", type=int, default=16)
    parser.add_argument("--min-weight", type=int, default=1)
    arguments = parser.parse_args()
    if arguments.max_plies < 0:
        parser.error("--max-plies must be non-negative")
    if arguments.min_weight < 1:
        parser.error("--min-weight must be positive")
    return arguments


def main() -> int:
    arguments = parse_arguments()
    try:
        counts = collect_counts(arguments.input, arguments.max_plies)
        write_book(arguments.output, counts, arguments.min_weight)
    except (OSError, RuntimeError, ValueError) as error:
        print(f"build_opening_book: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
