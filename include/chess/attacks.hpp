#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

#include "chess/bitboard.hpp"
#include "chess/types.hpp"

namespace chess {

// Ray directions in the order the move generator and its tests index them.
// "Increasing" rays (North, East, NorthEast, NorthWest) visit squares in
// ascending index order; the others in descending order.
enum class RayDirection : std::size_t {
    North,
    South,
    East,
    West,
    NorthEast,
    SouthEast,
    SouthWest,
    NorthWest,
};

namespace detail {

// One fancy-magic entry: attacks for `square` live at
// table[offset + (((occupied & mask) * magic) >> shift)].
struct Magic {
    Bitboard mask = 0;
    Bitboard magic = 0;
    std::uint32_t offset = 0;
    std::uint32_t shift = 0;
};

inline constexpr std::size_t kRookAttackTableSize = 102'400;
inline constexpr std::size_t kBishopAttackTableSize = 5'248;

struct AttackTables {
    std::array<std::array<Bitboard, 64>, 2> pawn{};  // attacked by a pawn
    std::array<Bitboard, 64> knight{};
    std::array<Bitboard, 64> king{};
    std::array<std::array<Bitboard, 8>, 64> rays{};  // indexed by RayDirection
    // Squares strictly between two aligned squares; 0 when not aligned.
    std::array<std::array<Bitboard, 64>, 64> between{};
    std::array<Magic, 64> rook_magics{};
    std::array<Magic, 64> bishop_magics{};
    std::array<Bitboard, kRookAttackTableSize> rook_attacks{};
    std::array<Bitboard, kBishopAttackTableSize> bishop_attacks{};
};

// Fills every table, searching magics with a fixed seed (deterministic).
bool initialize_attack_tables(AttackTables& tables);

// Constant-initialized storage, filled once during dynamic initialization
// before main and read-only afterwards. As inline variables they are
// initialized before any later global in every translation unit that
// includes this header (movegen.hpp does).
inline AttackTables attack_tables;
inline const bool attack_tables_ready = initialize_attack_tables(attack_tables);

}  // namespace detail

inline Bitboard pawn_attacks(Color color, Square square) noexcept {
    return detail::attack_tables.pawn[color_index(color)][square];
}

inline Bitboard knight_attacks(Square square) noexcept {
    return detail::attack_tables.knight[square];
}

inline Bitboard king_attacks(Square square) noexcept {
    return detail::attack_tables.king[square];
}

inline Bitboard bishop_attacks(Square square, Bitboard occupied) noexcept {
    const auto& magic = detail::attack_tables.bishop_magics[square];
    return detail::attack_tables.bishop_attacks
        [magic.offset + (((occupied & magic.mask) * magic.magic) >> magic.shift)];
}

inline Bitboard rook_attacks(Square square, Bitboard occupied) noexcept {
    const auto& magic = detail::attack_tables.rook_magics[square];
    return detail::attack_tables.rook_attacks
        [magic.offset + (((occupied & magic.mask) * magic.magic) >> magic.shift)];
}

inline Bitboard queen_attacks(Square square, Bitboard occupied) noexcept {
    return bishop_attacks(square, occupied) | rook_attacks(square, occupied);
}

// Every square from `square` (exclusive) to the board edge in `direction`.
inline Bitboard ray(Square square, RayDirection direction) noexcept {
    return detail::attack_tables.rays[square][static_cast<std::size_t>(direction)];
}

inline Bitboard between(Square from, Square to) noexcept {
    return detail::attack_tables.between[from][to];
}

}  // namespace chess
