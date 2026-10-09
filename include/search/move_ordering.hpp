#pragma once

#include <array>
#include <cstdint>
#include <optional>

#include "chess/movegen.hpp"
#include "eval/evaluator.hpp"

namespace search {

using Score = eval::Score;

constexpr int kMaxMoveOrderingPly = 128;

struct MoveOrderingState {
    std::optional<chess::Move> hash_move;
    std::array<std::array<chess::Move, 2>, kMaxMoveOrderingPly> killers{};
    std::array<std::array<std::array<Score, 64>, 64>, 2> history{};
};

void order_moves(const chess::Position& position, chess::MoveList& moves,
                 const MoveOrderingState& state, int ply);

// Per-node cache of capture exchange estimates, indexed by move-list slot.
// SEE depends only on the node's position, so it is computed once per move;
// history and killer scores are re-read because child searches update them.
struct ExchangeCache {
    std::array<Score, 256> value{};
    std::array<bool, 256> known{};
};

void pick_next_move(const chess::Position& position, chess::MoveList& moves,
                    const MoveOrderingState& state, int ply,
                    std::uint16_t index, ExchangeCache* cache = nullptr);

// Full swap-list static exchange evaluation of a capture in centipawns
// (pawn 100, knight 320, bishop 330, rook 500, queen 900), including x-ray
// attackers. Pins are ignored. Used for quiescence pruning only; move
// ordering keeps the one-recapture estimate.
Score see(const chess::Position& position, const chess::Move& move);

void record_quiet_cutoff(const chess::Position& position,
                         const chess::Move& move, int depth, int ply,
                         MoveOrderingState& state);

}  // namespace search
