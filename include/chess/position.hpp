#pragma once

#include <array>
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
    std::vector<std::uint64_t> history_;
    std::size_t repetition_start_ = 0;
};

void make_move(Position& position, Move move, StateInfo& state);
void unmake_move(Position& position, Move move, const StateInfo& state);
bool is_threefold_repetition(const Position& position);

}  // namespace chess
