#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>

#include "chess/movegen.hpp"
#include "eval/evaluator.hpp"
#include "search/search_params.hpp"

namespace search {

using Score = eval::Score;

// Compile-time A/B switches; override with -DCHESS_HISTORY_MALUS=0 etc.
#ifndef CHESS_HISTORY_MALUS
#define CHESS_HISTORY_MALUS 1
#endif
#ifndef CHESS_HISTORY_AGING
#define CHESS_HISTORY_AGING 1
#endif

constexpr int kMaxMoveOrderingPly = 128;

// Butterfly (quiet-move) history, indexed [side to move][from][to].
//
// Updates use the bounded "gravity" rule
//     h += bonus - h * |bonus| / kHistoryMax
// with |bonus| <= kHistoryMax. For h in [-kHistoryMax, kHistoryMax] the
// exact result is h * (1 - |bonus| / kHistoryMax) + bonus, a convex
// combination of h and sign(bonus) * kHistoryMax, so it stays in range; the
// truncating division can only move the result toward zero by less than one,
// which keeps the integer result in range as well. Entries therefore always
// fit in int16_t, and the product h * |bonus| (at most 2^28) fits in int.
inline constexpr int kHistoryMax = 16384;
// Default of the tunable HistBonusMax parameter (search_params.hpp).
inline constexpr int kHistoryMaxBonus = params::defaults::HistBonusMax;
// Penalize quiet moves searched before a quiet beta cutoff at the same node.
// (A malus was rejected on October 10 with the old unbounded table.)
inline constexpr bool kHistoryMalus = CHESS_HISTORY_MALUS;
// Halve every entry at the start of each search instead of clearing it.
inline constexpr bool kHistoryAging = CHESS_HISTORY_AGING;

static_assert(params::kSpecs[static_cast<std::size_t>(params::Id::HistBonusMax)]
                  .max <= kHistoryMax);
static_assert(params::kSpecs[static_cast<std::size_t>(params::Id::HistMalusMax)]
                  .max <= kHistoryMax);
static_assert(kHistoryMax <= std::numeric_limits<std::int16_t>::max());
static_assert(static_cast<long long>(kHistoryMax) * kHistoryMax <=
              std::numeric_limits<int>::max());

CHESS_PARAM_CONSTEXPR int history_bonus(int depth) {
    return std::min(SEARCH_PARAM(HistBonusQuad) * depth * depth +
                        SEARCH_PARAM(HistBonusLinear) * depth,
                    SEARCH_PARAM(HistBonusMax));
}

// Magnitude of the malus given to moves searched before a cutoff move.
CHESS_PARAM_CONSTEXPR int history_malus(int depth) {
    return std::min(SEARCH_PARAM(HistMalusQuad) * depth * depth +
                        SEARCH_PARAM(HistMalusLinear) * depth,
                    SEARCH_PARAM(HistMalusMax));
}

// One gravity update; |bonus| must not exceed kHistoryMax.
constexpr void apply_history_bonus(std::int16_t& entry, int bonus) {
    const int value = entry;
    const int magnitude = bonus < 0 ? -bonus : bonus;
    entry = static_cast<std::int16_t>(value + bonus -
                                      value * magnitude / kHistoryMax);
}

struct ButterflyHistory {
    std::array<std::array<std::array<std::int16_t, 64>, 64>, 2> table{};

    void clear() noexcept;
    // Halves every entry (rounding toward zero).
    void age() noexcept;
};

// Continuation history: how well a quiet move (moving piece, to-square)
// has done as a reply to an earlier move (its moving piece, to-square) one,
// two or four plies before. One table per thread serves every offset.
// Pieces are indexed by chess::Piece value (0, Empty, is unused). Entries
// use the same gravity rule and bound as ButterflyHistory.
using PieceToHistory = std::array<std::array<std::int16_t, 64>, 13>;

struct ContinuationHistory {
    std::array<std::array<PieceToHistory, 64>, 13> table{};

    // The row of continuation entries following `piece` moving to `to`.
    PieceToHistory& row(chess::Piece piece, chess::Square to) noexcept {
        return table[static_cast<std::size_t>(piece)][to];
    }
    void clear() noexcept;
    // Halves every entry (rounding toward zero).
    void age() noexcept;
};

// Capture history, indexed [moving piece][to][captured piece type]: how well
// a capture (or a non-capturing promotion, captured type None) has done.
// Same gravity rule and bound as ButterflyHistory.
struct CaptureHistory {
    std::array<std::array<std::array<std::int16_t, 7>, 64>, 13> table{};

    void clear() noexcept;
    // Halves every entry (rounding toward zero).
    void age() noexcept;
};

// Continuation rows consulted for a node's quiet moves: the moves made 1, 2
// and 4 plies before it (null when that ply was a null move, does not
// exist, or the table is off).
inline constexpr std::size_t kContinuationPlies = 3;
inline constexpr std::array<int, kContinuationPlies> kContinuationOffsets{
    1, 2, 4};

// The combined quiet history of a move is
//     butterfly + cont(1) + cont(2) + cont(4) / 2
// so its magnitude is at most 3.5 * kHistoryMax.
inline constexpr int kQuietHistoryMax = 7 * kHistoryMax / 2;

// Capture ordering: winning and equal captures (one-recapture estimate >= 0)
// score kGoodCaptureBase + kCaptureVictimWeight * (victim + promotion gain)
// + capture history / kCaptureHistoryOrderDivisor; losing ones score
// kBadCaptureBase + exchange + capture history / kCaptureHistoryOrderDivisor
// / 4, so they stay below every quiet move.
inline constexpr int kCaptureVictimWeight = 16;
// Default of the tunable CaptHistOrderDivisor parameter.
inline constexpr int kCaptureHistoryOrderDivisor =
    params::defaults::CaptHistOrderDivisor;

struct MoveOrderingState {
    std::optional<chess::Move> hash_move;
    std::array<std::array<chess::Move, 2>, kMaxMoveOrderingPly> killers{};
    // Quiet-move history; null orders quiet moves without history.
    ButterflyHistory* history = nullptr;
    // Per-node continuation rows (see kContinuationOffsets); the search
    // resets them before every pick because child nodes overwrite them.
    std::array<PieceToHistory*, kContinuationPlies> continuation{};
    // Capture history; null orders captures without it.
    CaptureHistory* capture_history = nullptr;
};

// Combined quiet history of `move` (see kQuietHistoryMax) for the side to
// move in `position`, from the state's butterfly and continuation tables.
int quiet_history(const chess::Position& position, const chess::Move& move,
                  const MoveOrderingState& state) noexcept;
// The capture-history entry of a capture or promotion (0 without a table).
int capture_history(const chess::Position& position, const chess::Move& move,
                    const MoveOrderingState& state) noexcept;

void order_moves(const chess::Position& position, chess::MoveList& moves,
                 const MoveOrderingState& state, int ply);

// Per-node cache of capture exchange estimates, indexed by move-list slot.
// SEE depends only on the node's position, so it is computed once per move;
// history and killer scores are re-read because child searches update them.
struct ExchangeCache {
    std::array<Score, 256> value{};
    std::array<bool, 256> known{};
};

// Moves the best-scored move of moves[index..] to `index` and returns its
// ordering score (0 when `index` is past the end).
Score pick_next_move(const chess::Position& position, chess::MoveList& moves,
                     const MoveOrderingState& state, int ply,
                     std::uint16_t index, ExchangeCache* cache = nullptr);

// Full swap-list static exchange evaluation of a move in centipawns
// (pawn 100, knight 320, bishop 330, rook 500, queen 900), including x-ray
// attackers; a quiet move scores 0 minus what it loses on its target square.
// Pins are ignored. Used for quiescence and main-search pruning; move
// ordering keeps the one-recapture estimate.
Score see(const chess::Position& position, const chess::Move& move);

// A quiet beta cutoff by `move`: updates the killers, gives `move` a
// butterfly and continuation history bonus (every non-null row of
// state.continuation) and, when kHistoryMalus is on, gives each of
// `searched_quiets` (quiet moves searched before it at this node) the
// matching malus.
void record_quiet_cutoff(const chess::Position& position,
                         const chess::Move& move, int depth, int ply,
                         MoveOrderingState& state,
                         const chess::Move* searched_quiets = nullptr,
                         int searched_quiet_count = 0);

// A beta cutoff at a node: a capture/promotion `cutoff` (null when the
// cutoff move was quiet) gets a capture-history bonus, and every one of
// `searched_captures` (captures and promotions searched before the cutoff
// move) the matching malus.
void record_capture_cutoff(const chess::Position& position,
                           const chess::Move* cutoff, int depth,
                           MoveOrderingState& state,
                           const chess::Move* searched_captures,
                           int searched_capture_count);

}  // namespace search
