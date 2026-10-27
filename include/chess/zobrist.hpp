#pragma once

#include <array>
#include <cstdint>

namespace chess {

class Position;

struct ZobristKeys {
    std::array<std::array<std::array<std::uint64_t, 64>, 6>, 2> pieces{};
    std::array<std::uint64_t, 16> castling{};
    std::array<std::uint64_t, 8> en_passant_file{};
    std::uint64_t side_to_move = 0;
};

const ZobristKeys& zobrist_keys();
std::uint64_t compute_zobrist(const Position& position);
// XOR of the piece keys of every pawn on the board.
std::uint64_t compute_pawn_zobrist(const Position& position);

}  // namespace chess
