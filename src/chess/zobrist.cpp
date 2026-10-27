#include "chess/zobrist.hpp"

#include <bit>

#include "chess/position.hpp"

namespace chess {

namespace {

std::uint64_t splitmix64(std::uint64_t& state) {
    state += 0x9E3779B97F4A7C15ULL;
    auto value = state;
    value = (value ^ (value >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    value = (value ^ (value >> 27U)) * 0x94D049BB133111EBULL;
    return value ^ (value >> 31U);
}

ZobristKeys make_keys() {
    ZobristKeys keys;
    std::uint64_t state = 0xC0FFEE1234567890ULL;

    for (auto& colors : keys.pieces) {
        for (auto& types : colors) {
            for (auto& square : types) {
                square = splitmix64(state);
            }
        }
    }
    for (auto& value : keys.castling) {
        value = splitmix64(state);
    }
    for (auto& value : keys.en_passant_file) {
        value = splitmix64(state);
    }
    keys.side_to_move = splitmix64(state);
    return keys;
}

}  // namespace

const ZobristKeys& zobrist_keys() {
    static const auto keys = make_keys();
    return keys;
}

std::uint64_t compute_zobrist(const Position& position) {
    const auto& keys = zobrist_keys();
    std::uint64_t key = 0;

    for (Square square = 0; square < 64U; ++square) {
        const auto piece = position.piece_at(square);
        if (piece == Piece::Empty) {
            continue;
        }

        const auto color = color_index(piece_color(piece));
        const auto type = static_cast<std::size_t>(piece_type(piece)) - 1U;
        key ^= keys.pieces[color][type][square];
    }

    key ^= keys.castling[position.castling_rights()];
    if (const auto en_passant = position.en_passant_square()) {
        key ^= keys.en_passant_file[file_of(*en_passant)];
    }
    if (position.side_to_move() == Color::Black) {
        key ^= keys.side_to_move;
    }
    return key;
}

std::uint64_t compute_pawn_zobrist(const Position& position) {
    const auto& keys = zobrist_keys();
    std::uint64_t key = 0;
    constexpr auto pawn = static_cast<std::size_t>(PieceType::Pawn) - 1U;
    for (const auto color : {Color::White, Color::Black}) {
        auto pawns = position.pieces(color, PieceType::Pawn);
        while (pawns != 0U) {
            const auto square = static_cast<Square>(std::countr_zero(pawns));
            pawns &= pawns - 1U;
            key ^= keys.pieces[color_index(color)][pawn][square];
        }
    }
    return key;
}

}  // namespace chess
