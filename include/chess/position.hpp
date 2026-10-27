#pragma once

#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include "chess/move.hpp"
#include "chess/types.hpp"

namespace chess {

inline constexpr std::uint16_t kFiftyMoveRuleHalfmoves = 100;

class Position {
public:
    static Position empty();
    static Position startpos();
    Position copy_without_history() const;

    Color side_to_move() const noexcept;
    Piece piece_at(Square square) const noexcept;
    Bitboard pieces(Color color, PieceType type) const noexcept;
    Bitboard occupancy(Color color) const noexcept;
    Bitboard occupancy() const noexcept;
    const std::array<Piece, 64>& board() const noexcept;

    std::uint8_t castling_rights() const noexcept;
    std::optional<Square> en_passant_square() const noexcept;
    std::uint16_t halfmove_clock() const noexcept;
    std::uint16_t fullmove_number() const noexcept;
    std::uint64_t key() const noexcept;
    // Zobrist key of the pawns alone (both colours; no side to move,
    // castling or en passant), maintained incrementally by make/unmake.
    std::uint64_t pawn_key() const noexcept;
    const std::vector<std::uint64_t>& history() const noexcept;

    std::string fen() const;
    bool in_check(Color color) const;

    void set_piece(Square square, Piece piece);
    void clear_square(Square square);
    void set_side_to_move(Color color) noexcept;
    void set_castling_rights(std::uint8_t rights) noexcept;
    void set_en_passant_square(std::optional<Square> square) noexcept;
    void set_halfmove_clock(std::uint16_t clock) noexcept;
    void set_fullmove_number(std::uint16_t number) noexcept;
    void set_key(std::uint64_t key) noexcept;
    // Recomputes both the full key and the pawn key from the board.
    void rebuild_key();
    void reserve_history(std::size_t capacity);
    void initialize_history();

private:
    friend void make_move(Position& position, Move move, StateInfo& state);
    friend void unmake_move(Position& position, Move move,
                            const StateInfo& state);
    friend bool is_threefold_repetition(const Position& position);

    std::array<Piece, 64> board_{};
    std::array<std::array<Bitboard, 6>, 2> pieces_{};
    std::array<Bitboard, 2> occupancy_{};
    Color side_to_move_ = Color::White;
    std::uint8_t castling_rights_ = 0;
    std::optional<Square> en_passant_square_;
    std::uint16_t halfmove_clock_ = 0;
    std::uint16_t fullmove_number_ = 1;
    std::uint64_t key_ = 0;
    std::uint64_t pawn_key_ = 0;
    std::vector<std::uint64_t> history_;
    std::size_t repetition_start_ = 0;
};

void make_move(Position& position, Move move, StateInfo& state);
void unmake_move(Position& position, Move move, const StateInfo& state);
bool is_threefold_repetition(const Position& position);

// Hot accessors are defined here so move generation and search inline them.
inline Color Position::side_to_move() const noexcept {
    return side_to_move_;
}

inline Piece Position::piece_at(Square square) const noexcept {
    assert(square < 64U);
    return board_[square];
}

inline Bitboard Position::pieces(Color color, PieceType type) const noexcept {
    if (type == PieceType::None) {
        return 0;
    }
    return pieces_[color_index(color)]
                  [static_cast<std::size_t>(type) - 1U];
}

inline Bitboard Position::occupancy(Color color) const noexcept {
    return occupancy_[color_index(color)];
}

inline Bitboard Position::occupancy() const noexcept {
    return occupancy_[0] | occupancy_[1];
}

inline const std::array<Piece, 64>& Position::board() const noexcept {
    return board_;
}

inline std::uint8_t Position::castling_rights() const noexcept {
    return castling_rights_;
}

inline std::optional<Square> Position::en_passant_square() const noexcept {
    return en_passant_square_;
}

inline std::uint16_t Position::halfmove_clock() const noexcept {
    return halfmove_clock_;
}

inline std::uint64_t Position::key() const noexcept {
    return key_;
}

inline std::uint64_t Position::pawn_key() const noexcept {
    return pawn_key_;
}

}  // namespace chess
