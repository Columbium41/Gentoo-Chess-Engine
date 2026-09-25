"""Strict standard-chess PGN import for the NNUE training pipeline."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator


PARSER_VERSION = "1"
_STANDARD_VARIANTS = {"", "standard", "chess"}
_GAME_ID_HEADERS = ("GameId", "GameID", "Game_Id", "Id", "UUID")


class PgnImportError(ValueError):
    """Raised when a PGN is not a valid standard-chess game."""


@dataclass(frozen=True)
class ImportedGame:
    """A validated mainline with enough metadata for deterministic sampling."""

    game_id: str
    headers: dict[str, str]
    initial_fen: str
    moves: tuple[str, ...]


def _chess_modules():
    try:
        import chess
        import chess.pgn
    except ModuleNotFoundError as error:
        raise PgnImportError(
            "Phase 6.2 requires python-chess; install the training dependencies"
        ) from error
    return chess, chess.pgn


def _header_game_id(headers: dict[str, str]) -> str | None:
    for name in _GAME_ID_HEADERS:
        value = headers.get(name, "").strip()
        if value and value != "?":
            return value
    return None


def _fallback_game_id(
    headers: dict[str, str], initial_fen: str, moves: tuple[str, ...]
) -> str:
    identity = {
        "initial_fen": initial_fen,
        "moves": moves,
        "headers": {
            name: headers.get(name, "")
            for name in ("Date", "Round", "Site", "White", "Black")
        },
    }
    payload = json.dumps(identity, sort_keys=True, separators=(",", ":"))
    return f"game-{hashlib.sha256(payload.encode('utf-8')).hexdigest()[:16]}"


def _parse_game(game, chess, path: Path, game_number: int) -> ImportedGame:
    headers = {str(key): str(value) for key, value in game.headers.items()}
    variant = headers.get("Variant", "").strip().lower()
    if variant not in _STANDARD_VARIANTS:
        raise PgnImportError(
            f"{path}: game {game_number}: unsupported variant {headers['Variant']!r}"
        )
    if headers.get("SetUp") == "1" and not headers.get("FEN", "").strip():
        raise PgnImportError(
            f"{path}: game {game_number}: SetUp=1 requires a FEN header"
        )

    errors = list(getattr(game, "errors", ()))
    if errors:
        error = errors[0]
        raise PgnImportError(
            f"{path}: game {game_number}: invalid movetext: {error}"
        ) from error

    try:
        board = game.board()
    except Exception as error:
        raise PgnImportError(
            f"{path}: game {game_number}: invalid starting position: {error}"
        ) from error
    if getattr(board, "chess960", False):
        raise PgnImportError(
            f"{path}: game {game_number}: Chess960 is not standard chess"
        )
    if not board.is_valid():
        raise PgnImportError(
            f"{path}: game {game_number}: invalid starting position"
        )

    initial_fen = board.fen(en_passant="fen")
    moves: list[str] = []
    try:
        for ply, move in enumerate(game.mainline_moves(), 1):
            if move not in board.legal_moves:
                raise PgnImportError(
                    f"{path}: game {game_number}, ply {ply}: illegal move {move}"
                )
            moves.append(move.uci())
            board.push(move)
    except PgnImportError:
        raise
    except Exception as error:
        raise PgnImportError(
            f"{path}: game {game_number}: invalid movetext: {error}"
        ) from error

    game_id = _header_game_id(headers) or _fallback_game_id(
        headers, initial_fen, tuple(moves)
    )
    return ImportedGame(
        game_id=game_id,
        headers=headers,
        initial_fen=initial_fen,
        moves=tuple(moves),
    )


def iter_games(path: Path) -> Iterator[ImportedGame]:
    """Yield validated standard-chess games from a UTF-8 PGN file."""
    chess, pgn = _chess_modules()

    class QuietGameBuilder(pgn.GameBuilder):
        def handle_error(self, error: Exception) -> None:
            self.game.errors.append(error)

    path = Path(path)
    with path.open("r", encoding="utf-8", newline="") as handle:
        game_number = 0
        while True:
            game = pgn.read_game(handle, Visitor=QuietGameBuilder)
            if game is None:
                break
            game_number += 1
            yield _parse_game(game, chess, path, game_number)


def load_games(path: Path) -> list[ImportedGame]:
    """Load and validate all games in ``path``."""
    return list(iter_games(path))


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="UTF-8 standard-chess PGN")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--min-ply", type=int, default=8)
    parser.add_argument("--sample-every", type=int, default=1)
    parser.add_argument("--sample-rate", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if __package__ in (None, ""):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from training.nnue.sample_positions import sample_master_games

    records = sample_master_games(
        args.input,
        output=args.output,
        manifest=args.manifest,
        min_ply=args.min_ply,
        sample_every=args.sample_every,
        sample_rate=args.sample_rate,
        seed=args.seed,
    )
    print(f"sampled {len(records)} positions from {args.input}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
