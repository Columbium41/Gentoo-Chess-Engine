#include <cassert>

#include "chess/bitboard.hpp"
#include "chess/types.hpp"

int main() {
    using chess::Bitboard;
    using chess::Color;
    using chess::Square;

    assert(chess::popcount(Bitboard{0}) == 0);
    assert(chess::popcount(~Bitboard{0}) == 64);

    for (Square square = 0; square < 64; ++square) {
        assert(chess::square_bit(square) == (Bitboard{1} << square));
    }

    Bitboard bits = chess::square_bit(0) | chess::square_bit(63);
    assert(chess::pop_lsb(bits) == 0);
    assert(bits == chess::square_bit(63));
    assert(chess::pop_lsb(bits) == 63);
    assert(bits == 0);

    assert(chess::opposite(Color::White) == Color::Black);
    assert(chess::opposite(Color::Black) == Color::White);
}
