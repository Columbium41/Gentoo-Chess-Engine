#pragma once

#include <array>

#include "chess/move.hpp"
#include "chess/position.hpp"

namespace chess {

struct MoveList {
    std::array<Move, 256> moves{};
    std::uint16_t size = 0;
};

MoveList generate_legal_moves(Position& position);
MoveList generate_quiescence_moves(Position& position,
                                    bool& has_legal_moves);
MoveList generate_quiescence_moves(Position& position);
MoveList generate_legal_moves(const Position& position);
bool is_square_attacked(const Position& position, Square square, Color by_color);

}  // namespace chess
