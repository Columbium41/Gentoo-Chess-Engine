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

void pick_next_move(const chess::Position& position, chess::MoveList& moves,
                    const MoveOrderingState& state, int ply,
                    std::uint16_t index);

void record_quiet_cutoff(const chess::Position& position,
                         const chess::Move& move, int depth, int ply,
                         MoveOrderingState& state);

}  // namespace search
