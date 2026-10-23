#pragma once

#include <array>

#include "chess/attacks.hpp"
#include "chess/move.hpp"
#include "chess/position.hpp"

namespace chess {

struct MoveList {
    std::array<Move, 256> moves{};
    std::uint16_t size = 0;
};

MoveList generate_pseudo_legal_moves(const Position& position);
MoveList generate_legal_moves(Position& position);
// Captures, en passant, promotions, and (when include_quiet_checks) quiet
// checking moves; every legal move when in check. has_legal_moves reports
// whether the side to move has any legal move. The two-argument overload
// includes quiet checks.
MoveList generate_quiescence_moves(Position& position,
                                    bool& has_legal_moves,
                                    bool include_quiet_checks);
MoveList generate_quiescence_moves(Position& position,
                                    bool& has_legal_moves);
MoveList generate_quiescence_moves(Position& position);
MoveList generate_legal_moves(const Position& position);
// The legal tactical moves (captures, en passant, promotions) and the legal
// quiet moves (the rest, including castling), each in the relative order of
// generate_legal_moves.
MoveList generate_legal_tactical_moves(Position& position);
MoveList generate_legal_quiet_moves(Position& position);
// Whether `move` (for example a transposition-table move) is in
// generate_legal_moves(position).
bool is_legal_move(Position& position, Move move);
bool is_square_attacked(const Position& position, Square square, Color by_color);
// Attack test against an arbitrary occupancy. Pieces of `by_color` on
// `excluded_attackers` squares are ignored as attackers (they may still block
// if present in `occupied`).
bool is_square_attacked(const Position& position, Square square, Color by_color,
                        Bitboard occupied, Bitboard excluded_attackers);
// Exactly whether making `move` (pseudo-legal for the side to move) leaves
// the opponent in check. Castling, en passant, and promotions use
// make/unmake internally; the position is unchanged on return.
bool gives_check(Position& position, Move move);

}  // namespace chess
