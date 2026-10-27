#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>

#include "chess/types.hpp"

namespace chess {

enum class MoveFlag : std::uint8_t {
    Quiet,
    Capture,
    EnPassant,
    Castle,
    Promotion,
};

struct Move {
    Square from = 0;
    Square to = 0;
    PieceType promotion = PieceType::None;
    MoveFlag flag = MoveFlag::Quiet;
};

struct StateInfo {
    Piece moving_piece = Piece::Empty;
    Piece captured_piece = Piece::Empty;
    Square captured_square = 0;
    std::uint8_t castling_rights = 0;
    std::optional<Square> en_passant_square;
    std::uint16_t halfmove_clock = 0;
    std::uint16_t fullmove_number = 1;
    Color side_to_move = Color::White;
    std::uint64_t key = 0;
    std::uint64_t pawn_key = 0;
    std::size_t history_size = 0;
    std::size_t repetition_start = 0;
};

}  // namespace chess
