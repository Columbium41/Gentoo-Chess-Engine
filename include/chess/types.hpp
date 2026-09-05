#pragma once

#include <cstdint>

namespace chess {

using Bitboard = std::uint64_t;
using Square = std::uint8_t;

enum class Color : std::uint8_t {
    White,
    Black,
};

enum class PieceType : std::uint8_t {
    None,
    Pawn,
    Knight,
    Bishop,
    Rook,
    Queen,
    King,
};

enum class Piece : std::uint8_t {
    Empty,
    WhitePawn,
    WhiteKnight,
    WhiteBishop,
    WhiteRook,
    WhiteQueen,
    WhiteKing,
    BlackPawn,
    BlackKnight,
    BlackBishop,
    BlackRook,
    BlackQueen,
    BlackKing,
};

enum CastlingRight : std::uint8_t {
    WhiteKingSide = 1U,
    WhiteQueenSide = 2U,
    BlackKingSide = 4U,
    BlackQueenSide = 8U,
};

constexpr Color opposite(Color color) noexcept {
    return color == Color::White ? Color::Black : Color::White;
}

constexpr std::uint8_t color_index(Color color) noexcept {
    return color == Color::White ? 0 : 1;
}

constexpr Piece make_piece(Color color, PieceType type) noexcept {
    if (type == PieceType::None) {
        return Piece::Empty;
    }

    const auto value = static_cast<unsigned int>(color_index(color)) * 6U +
                       static_cast<unsigned int>(type);
    return static_cast<Piece>(value);
}

constexpr bool is_empty(Piece piece) noexcept {
    return piece == Piece::Empty;
}

constexpr Color piece_color(Piece piece) noexcept {
    if (piece == Piece::Empty) {
        return Color::White;
    }

    const auto value = static_cast<unsigned int>(piece);
    return value <= 6U ? Color::White : Color::Black;
}

constexpr PieceType piece_type(Piece piece) noexcept {
    if (piece == Piece::Empty) {
        return PieceType::None;
    }

    const auto value = static_cast<unsigned int>(piece);
    const auto type = ((value - 1U) % 6U) + 1U;
    return static_cast<PieceType>(type);
}

constexpr std::uint8_t file_of(Square square) noexcept {
    return static_cast<std::uint8_t>(square & 7U);
}

constexpr std::uint8_t rank_of(Square square) noexcept {
    return static_cast<std::uint8_t>(square >> 3U);
}

constexpr Square make_square(std::uint8_t file, std::uint8_t rank) noexcept {
    return static_cast<Square>(static_cast<unsigned int>(rank) * 8U + file);
}

}  // namespace chess
