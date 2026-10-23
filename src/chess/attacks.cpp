#include "chess/attacks.hpp"

#include <cassert>
#include <utility>
#include <vector>

namespace chess::detail {

namespace {

constexpr std::array<std::pair<int, int>, 8> knight_offsets{{
    {1, 2}, {2, 1}, {2, -1}, {1, -2},
    {-1, -2}, {-2, -1}, {-2, 1}, {-1, 2},
}};

constexpr std::array<std::pair<int, int>, 8> king_offsets{{
    {1, 1}, {1, 0}, {1, -1}, {0, -1},
    {-1, -1}, {-1, 0}, {-1, 1}, {0, 1},
}};

// Indexed by RayDirection.
constexpr std::array<std::pair<int, int>, 8> ray_offsets{{
    {0, 1}, {0, -1}, {1, 0}, {-1, 0},
    {1, 1}, {1, -1}, {-1, -1}, {-1, 1},
}};

bool on_board(int file, int rank) {
    return file >= 0 && file < 8 && rank >= 0 && rank < 8;
}

Square square_at(int file, int rank) {
    assert(on_board(file, rank));
    return make_square(static_cast<std::uint8_t>(file),
                       static_cast<std::uint8_t>(rank));
}

// Reference slider attacks by walking each ray up to the first blocker.
// `first_direction` selects rook (0) or bishop (4) rays.
Bitboard walk_attacks(Square square, Bitboard occupied,
                      std::size_t first_direction) {
    Bitboard attacks = 0;
    for (std::size_t direction = first_direction;
         direction < first_direction + 4U; ++direction) {
        int file = static_cast<int>(file_of(square)) + ray_offsets[direction].first;
        int rank = static_cast<int>(rank_of(square)) + ray_offsets[direction].second;
        while (on_board(file, rank)) {
            const auto target = square_bit(square_at(file, rank));
            attacks |= target;
            if ((occupied & target) != 0) {
                break;
            }
            file += ray_offsets[direction].first;
            rank += ray_offsets[direction].second;
        }
    }
    return attacks;
}

// Squares whose occupancy can change the attacks: each ray without its
// final (edge) square.
Bitboard relevant_mask(Square square, std::size_t first_direction) {
    Bitboard mask = 0;
    for (std::size_t direction = first_direction;
         direction < first_direction + 4U; ++direction) {
        int file = static_cast<int>(file_of(square)) + ray_offsets[direction].first;
        int rank = static_cast<int>(rank_of(square)) + ray_offsets[direction].second;
        while (on_board(file + ray_offsets[direction].first,
                        rank + ray_offsets[direction].second)) {
            mask |= square_bit(square_at(file, rank));
            file += ray_offsets[direction].first;
            rank += ray_offsets[direction].second;
        }
    }
    return mask;
}

// xorshift64* with a fixed seed, so the magics (and tables) are identical in
// every run.
class Random {
public:
    explicit Random(std::uint64_t seed) : state_(seed) {}

    std::uint64_t next() {
        state_ ^= state_ >> 12U;
        state_ ^= state_ << 25U;
        state_ ^= state_ >> 27U;
        return state_ * 2685821657736338717ULL;
    }

    // Few set bits make good magic candidates.
    std::uint64_t sparse() { return next() & next() & next(); }

private:
    std::uint64_t state_;
};

template <std::size_t N>
void initialize_magics(std::array<Magic, 64>& magics,
                       std::array<Bitboard, N>& table,
                       std::size_t first_direction) {
    std::vector<Bitboard> occupancies(4096);
    std::vector<Bitboard> references(4096);
    std::vector<std::uint32_t> epoch(4096, 0);
    std::uint32_t attempt = 0;
    std::uint32_t offset = 0;
    // Per-rank seeds that find every magic within a few thousand candidates.
    constexpr std::array<std::uint64_t, 8> seeds{{
        728, 10316, 55013, 32803, 12281, 15100, 16645, 255,
    }};

    for (Square square = 0; square < 64U; ++square) {
        Random random(seeds[rank_of(square)]);
        auto& magic = magics[square];
        magic.mask = relevant_mask(square, first_direction);
        const auto bits = static_cast<std::uint32_t>(popcount(magic.mask));
        magic.shift = 64U - bits;
        magic.offset = offset;

        // Enumerate every subset of the mask (Carry-Rippler).
        std::size_t size = 0;
        Bitboard subset = 0;
        do {
            occupancies[size] = subset;
            references[size] = walk_attacks(square, subset, first_direction);
            ++size;
            subset = (subset - magic.mask) & magic.mask;
        } while (subset != 0);
        assert(size == (std::size_t{1} << bits));

        for (;;) {
            magic.magic = random.sparse();
            if (popcount((magic.mask * magic.magic) >> 56U) < 6) {
                continue;
            }
            ++attempt;
            std::size_t index = 0;
            for (; index < size; ++index) {
                const auto slot = static_cast<std::size_t>(
                    (occupancies[index] * magic.magic) >> magic.shift);
                auto& entry = table[offset + slot];
                if (epoch[slot] != attempt) {
                    epoch[slot] = attempt;
                    entry = references[index];
                } else if (entry != references[index]) {
                    break;
                }
            }
            if (index == size) {
                break;
            }
        }
        offset += static_cast<std::uint32_t>(size);
    }
    assert(offset == N);
}

}  // namespace

bool initialize_attack_tables(AttackTables& tables) {
    for (Square square = 0; square < 64U; ++square) {
        const auto file = static_cast<int>(file_of(square));
        const auto rank = static_cast<int>(rank_of(square));

        for (const auto color : {Color::White, Color::Black}) {
            const auto target_rank = rank + (color == Color::White ? 1 : -1);
            for (const auto file_delta : {-1, 1}) {
                if (on_board(file + file_delta, target_rank)) {
                    tables.pawn[color_index(color)][square] |=
                        square_bit(square_at(file + file_delta, target_rank));
                }
            }
        }
        for (const auto [file_delta, rank_delta] : knight_offsets) {
            if (on_board(file + file_delta, rank + rank_delta)) {
                tables.knight[square] |=
                    square_bit(square_at(file + file_delta, rank + rank_delta));
            }
        }
        for (const auto [file_delta, rank_delta] : king_offsets) {
            if (on_board(file + file_delta, rank + rank_delta)) {
                tables.king[square] |=
                    square_bit(square_at(file + file_delta, rank + rank_delta));
            }
        }
        for (std::size_t direction = 0; direction < ray_offsets.size();
             ++direction) {
            int target_file = file + ray_offsets[direction].first;
            int target_rank = rank + ray_offsets[direction].second;
            Bitboard path = 0;
            while (on_board(target_file, target_rank)) {
                const auto target = square_at(target_file, target_rank);
                tables.rays[square][direction] |= square_bit(target);
                tables.between[square][target] = path;
                path |= square_bit(target);
                target_file += ray_offsets[direction].first;
                target_rank += ray_offsets[direction].second;
            }
        }
    }
    initialize_magics(tables.rook_magics, tables.rook_attacks, 0);
    initialize_magics(tables.bishop_magics, tables.bishop_attacks, 4);
    return true;
}

}  // namespace chess::detail
