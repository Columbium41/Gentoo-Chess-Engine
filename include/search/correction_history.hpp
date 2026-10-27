#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>

#include "chess/types.hpp"
#include "eval/evaluator.hpp"

namespace search {

// Pawn-structure correction history: a per-thread table, indexed by side to
// move and pawn key, of how far search results have been from the static
// eval in positions with this pawn structure. The corrected static eval is
// raw + correction(...).
//
// Entries use the bounded gravity rule (see ButterflyHistory)
//     e += bonus - e * |bonus| / kCorrectionLimit,   |bonus| <= kLimit / 4,
// so they stay in [-kCorrectionLimit, kCorrectionLimit] and fit int16_t.
// One centipawn is kCorrectionGrain entry units, so a correction is at most
// kCorrectionLimit / kCorrectionGrain = 128 centipawns.
inline constexpr std::size_t kCorrectionHistorySize = 16384;
inline constexpr int kCorrectionLimit = 1024;
inline constexpr int kCorrectionMaxBonus = kCorrectionLimit / 4;
inline constexpr int kCorrectionGrain = 8;
// Bonus = (search score - corrected static eval) * depth / kCorrectionDepthDivisor.
inline constexpr int kCorrectionDepthDivisor = 8;

static_assert((kCorrectionHistorySize & (kCorrectionHistorySize - 1U)) == 0U);
static_assert(kCorrectionLimit <= std::numeric_limits<std::int16_t>::max());

struct PawnCorrectionHistory {
    std::array<std::array<std::int16_t, kCorrectionHistorySize>, 2> table{};

    void clear() noexcept {
        for (auto& side : table) {
            side.fill(0);
        }
    }

    std::int16_t& entry(chess::Color side, std::uint64_t pawn_key) noexcept {
        return table[chess::color_index(side)]
                    [static_cast<std::size_t>(pawn_key) &
                     (kCorrectionHistorySize - 1U)];
    }

    // Correction in centipawns for this side to move and pawn structure.
    eval::Score correction(chess::Color side,
                           std::uint64_t pawn_key) const noexcept {
        return table[chess::color_index(side)]
                    [static_cast<std::size_t>(pawn_key) &
                     (kCorrectionHistorySize - 1U)] /
               kCorrectionGrain;
    }

    // error = search score - corrected static eval (centipawns).
    void update(chess::Color side, std::uint64_t pawn_key, eval::Score error,
                int depth) noexcept {
        const int bonus = std::clamp(error * depth / kCorrectionDepthDivisor,
                                     -kCorrectionMaxBonus, kCorrectionMaxBonus);
        auto& value = entry(side, pawn_key);
        const int current = value;
        const int magnitude = bonus < 0 ? -bonus : bonus;
        value = static_cast<std::int16_t>(std::clamp(
            current + bonus - current * magnitude / kCorrectionLimit,
            -kCorrectionLimit, kCorrectionLimit));
    }
};

}  // namespace search
