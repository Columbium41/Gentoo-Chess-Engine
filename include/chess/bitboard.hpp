#pragma once

#include <cassert>
#include <bit>

#include "chess/types.hpp"

namespace chess {

constexpr Bitboard square_bit(Square square) noexcept {
    return Bitboard{1} << square;
}

inline int popcount(Bitboard board) noexcept {
    return std::popcount(board);
}

inline Square pop_lsb(Bitboard& board) noexcept {
    assert(board != 0);
    const auto square = std::countr_zero(board);
    board &= board - 1;
    return static_cast<Square>(square);
}

}  // namespace chess
