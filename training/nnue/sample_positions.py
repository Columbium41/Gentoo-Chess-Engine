"""Deterministic sampling and manifest output for imported chess positions."""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Iterator, Sequence

from training.import_pgn import (
    PARSER_VERSION,
    ImportedGame,
    PgnImportError,
    iter_games,
)


MASTER_GAME_SOURCE = 1
MANIFEST_VERSION = 1
# Sampling policy version 2 ply convention (shared by master sampling, self-play,
# and continuation augmentation):
#   ply             = plies since the supplied root position (root = 0). It drives
#                     min_ply, sample_every, descendant offsets, and PGN replay.
#   root_ply_offset = the root FEN's game ply: 2 * (fullmove - 1) + (1 if black
#                     to move else 0). It is 0 for startpos.
#   game_ply        = root_ply_offset + ply, the absolute game ply of the board.
#                     Phase classification uses game_ply.
# Version 1 used ply for phase, which mislabeled custom roots with fullmove > 1.
SAMPLE_POLICY_VERSION = 2
PLY_CONVENTION = (
    "ply=plies since root; root_ply_offset=FEN game-ply offset; "
    "game_ply=root_ply_offset+ply; phase uses game_ply"
)
_MASK64 = (1 << 64) - 1
_SPLITMIX_INCREMENT = 0x9E3779B97F4A7C15


@dataclass(frozen=True)
class SampledPosition:
    """A replayed position retaining provenance for later labeling/splitting."""

    game_id: str
    fen: str
    ply: int
    zobrist: int
    source: int
    phase: str
    root_ply_offset: int = 0
    game_ply: int = 0


def _splitmix64(state: int) -> tuple[int, int]:
    state = (state + _SPLITMIX_INCREMENT) & _MASK64
    value = state
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & _MASK64
    return state, (value ^ (value >> 31)) & _MASK64


def _zobrist_tables():
    state = 0xC0FFEE1234567890
    pieces = []
    for _color in range(2):
        color_keys = []
        for _piece_type in range(6):
            piece_keys = []
            for _square in range(64):
                state, value = _splitmix64(state)
                piece_keys.append(value)
            color_keys.append(piece_keys)
        pieces.append(color_keys)
    castling = []
    for _ in range(16):
        state, value = _splitmix64(state)
        castling.append(value)
    en_passant_file = []
    for _ in range(8):
        state, value = _splitmix64(state)
        en_passant_file.append(value)
    state, side_to_move = _splitmix64(state)
    return pieces, castling, en_passant_file, side_to_move


_PIECE_KEYS, _CASTLING_KEYS, _EN_PASSANT_KEYS, _SIDE_TO_MOVE_KEY = (
    _zobrist_tables()
)


def zobrist_key(board) -> int:
    """Compute the engine's deterministic Zobrist key for a python-chess board."""
    import chess

    key = 0
    for square, piece in board.piece_map().items():
        color = 0 if piece.color == chess.WHITE else 1
        key ^= _PIECE_KEYS[color][piece.piece_type - 1][square]

    castling = 0
    if board.has_kingside_castling_rights(chess.WHITE):
        castling |= 1
    if board.has_queenside_castling_rights(chess.WHITE):
        castling |= 2
    if board.has_kingside_castling_rights(chess.BLACK):
        castling |= 4
    if board.has_queenside_castling_rights(chess.BLACK):
        castling |= 8
    key ^= _CASTLING_KEYS[castling]

    if board.ep_square is not None:
        key ^= _EN_PASSANT_KEYS[board.ep_square & 7]
    if board.turn == chess.BLACK:
        key ^= _SIDE_TO_MOVE_KEY
    return key & _MASK64


def game_ply_of(board) -> int:
    """Absolute game ply implied by a board's fullmove number and side to move."""
    import chess

    return 2 * (board.fullmove_number - 1) + (1 if board.turn == chess.BLACK else 0)


def _phase(board, ply: int) -> str:
    import chess

    non_pawn_material = sum(
        len(board.pieces(piece_type, color))
        for color in (chess.WHITE, chess.BLACK)
        for piece_type in (
            chess.KNIGHT,
            chess.BISHOP,
            chess.ROOK,
            chess.QUEEN,
        )
    )
    if non_pawn_material <= 4:
        return "endgame"
    if ply < 16:
        return "opening"
    return "middlegame"


def _validate_policy(
    min_ply: int, sample_every: int, sample_rate: float
) -> None:
    if min_ply < 0:
        raise ValueError("min_ply must be non-negative")
    if sample_every < 1:
        raise ValueError("sample_every must be positive")
    if not 0.0 < sample_rate <= 1.0:
        raise ValueError("sample_rate must be in (0, 1]")


def _game_iter(games_or_path) -> Iterator[ImportedGame]:
    if isinstance(games_or_path, (str, Path)):
        yield from iter_games(Path(games_or_path))
        return
    yield from games_or_path


def sample_positions(
    games_or_path,
    *,
    min_ply: int = 8,
    sample_every: int = 1,
    sample_rate: float = 1.0,
    seed: int = 0,
    deduplicate: bool = True,
) -> list[SampledPosition]:
    """Replay games and return deterministic, provenance-rich samples."""
    _validate_policy(min_ply, sample_every, sample_rate)
    import chess

    chooser = random.Random(seed)
    seen: set[int] = set()
    records: list[SampledPosition] = []

    def maybe_add(game: ImportedGame, board, ply: int, offset: int) -> None:
        if ply < min_ply or (ply - min_ply) % sample_every != 0:
            return
        if sample_rate < 1.0 and chooser.random() >= sample_rate:
            return

        key = zobrist_key(board)
        if deduplicate and key in seen:
            return
        seen.add(key)
        records.append(
            SampledPosition(
                game_id=game.game_id,
                fen=board.fen(en_passant="fen"),
                ply=ply,
                zobrist=key,
                source=MASTER_GAME_SOURCE,
                phase=_phase(board, offset + ply),
                root_ply_offset=offset,
                game_ply=offset + ply,
            )
        )

    for game in _game_iter(games_or_path):
        board = chess.Board(game.initial_fen)
        offset = game_ply_of(board)
        maybe_add(game, board, 0, offset)
        for ply, uci in enumerate(game.moves, 1):
            move = chess.Move.from_uci(uci)
            if move not in board.legal_moves:
                raise PgnImportError(
                    f"game {game.game_id}: illegal move {uci} at ply {ply}"
                )
            board.push(move)
            maybe_add(game, board, ply, offset)

    return records


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _record_json(record: SampledPosition) -> dict[str, object]:
    return asdict(record)


def write_positions(path: Path, records: Iterable[SampledPosition]) -> int:
    """Write sampled positions as deterministic JSON Lines."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(
                json.dumps(_record_json(record), sort_keys=True, separators=(",", ":"))
                + "\n"
            )
            count += 1
    return count


def build_manifest(
    input_path: Path,
    records: Sequence[SampledPosition],
    *,
    min_ply: int,
    sample_every: int,
    sample_rate: float,
    seed: int,
    deduplicate: bool = True,
) -> dict[str, object]:
    """Build a reproducible manifest without timestamps or machine paths."""
    _validate_policy(min_ply, sample_every, sample_rate)
    input_path = Path(input_path)
    try:
        import chess

        chess_version = str(chess.__version__)
    except ModuleNotFoundError:
        chess_version = "unavailable"
    return {
        "manifest_version": MANIFEST_VERSION,
        "input_path": str(input_path),
        "input_sha256": _sha256(input_path),
        "parser_version": PARSER_VERSION,
        "python_chess_version": chess_version,
        "source": {"code": MASTER_GAME_SOURCE, "name": "master-game"},
        "sample_policy": {
            "version": SAMPLE_POLICY_VERSION,
            "ply_convention": PLY_CONVENTION,
            "deduplicate": deduplicate,
            "min_ply": min_ply,
            "sample_every": sample_every,
            "sample_rate": float(sample_rate),
            "seed": seed,
        },
        "record_count": len(records),
    }


def write_manifest(path: Path, manifest: dict[str, object]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def sample_master_games(
    input_path: Path,
    *,
    output: Path | None = None,
    manifest: Path | None = None,
    min_ply: int = 8,
    sample_every: int = 1,
    sample_rate: float = 1.0,
    seed: int = 0,
    deduplicate: bool = True,
) -> list[SampledPosition]:
    """Sample a master PGN and optionally write JSONL records plus a manifest."""
    records = sample_positions(
        input_path,
        min_ply=min_ply,
        sample_every=sample_every,
        sample_rate=sample_rate,
        seed=seed,
        deduplicate=deduplicate,
    )
    if output is not None:
        write_positions(output, records)
    if manifest is not None:
        write_manifest(
            manifest,
            build_manifest(
                input_path,
                records,
                min_ply=min_ply,
                sample_every=sample_every,
                sample_rate=sample_rate,
                seed=seed,
                deduplicate=deduplicate,
            ),
        )
    return records


__all__ = [
    "MANIFEST_VERSION",
    "MASTER_GAME_SOURCE",
    "PLY_CONVENTION",
    "SAMPLE_POLICY_VERSION",
    "SampledPosition",
    "game_ply_of",
    "build_manifest",
    "sample_master_games",
    "sample_positions",
    "write_manifest",
    "write_positions",
    "zobrist_key",
]
