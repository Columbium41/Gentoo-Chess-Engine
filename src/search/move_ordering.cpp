#include "search/move_ordering.hpp"

#include <algorithm>

namespace search {

namespace {

constexpr std::array<Score, 7> move_values{{
    0, 100, 320, 330, 500, 900, 0,
}};

bool same_move(const chess::Move& lhs, const chess::Move& rhs) {
    return lhs.from == rhs.from && lhs.to == rhs.to &&
           lhs.promotion == rhs.promotion && lhs.flag == rhs.flag;
}

bool is_capture(const chess::Position& position, const chess::Move& move) {
    return move.flag == chess::MoveFlag::EnPassant ||
           position.piece_at(move.to) != chess::Piece::Empty;
}

Score captured_value(const chess::Position& position,
                     const chess::Move& move) {
    if (move.flag == chess::MoveFlag::EnPassant) {
        return move_values[static_cast<std::size_t>(chess::PieceType::Pawn)];
    }
    return move_values[static_cast<std::size_t>(
        chess::piece_type(position.piece_at(move.to)))];
}

Score promotion_gain(const chess::Move& move) {
    if (move.promotion == chess::PieceType::None) {
        return 0;
    }
    return move_values[static_cast<std::size_t>(move.promotion)] -
           move_values[static_cast<std::size_t>(chess::PieceType::Pawn)];
}

Score static_exchange_evaluation(const chess::Position& position,
                                 const chess::Move& move) {
    // A bounded one-recapture estimate. It distinguishes an undefended
    // capture from a likely recapture without recursive move generation.
    // copy_without_history intentionally leaves history_ empty, so make_move
    // cannot grow a vector on this hot path.
    auto after_capture = position.copy_without_history();
    chess::StateInfo state;
    chess::make_move(after_capture, move, state);
    const auto gain = captured_value(position, move) + promotion_gain(move);
    if (!chess::is_square_attacked(after_capture, move.to,
                                   after_capture.side_to_move())) {
        return gain;
    }
    return gain - move_values[static_cast<std::size_t>(
                      chess::piece_type(position.piece_at(move.from)))];
}

Score move_order_score(const chess::Position& position,
                       const chess::Move& move,
                       const MoveOrderingState& state, int ply) {
    if (state.hash_move && same_move(move, *state.hash_move)) {
        return 1'000'000'000;
    }
    if (is_capture(position, move)) {
        const auto exchange = static_exchange_evaluation(position, move);
        if (exchange >= 0) {
            return 100'000'000 + exchange;
        }
        return -10'000'000 + exchange;
    }
    if (move.promotion != chess::PieceType::None) {
        return 95'000'000 + promotion_gain(move);
    }
    if (ply < kMaxMoveOrderingPly) {
        if (same_move(move, state.killers[static_cast<std::size_t>(ply)][0])) {
            return 90'000'000;
        }
        if (same_move(move, state.killers[static_cast<std::size_t>(ply)][1])) {
            return 89'000'000;
        }
    }
    return state.history[chess::color_index(position.side_to_move())]
                        [move.from][move.to];
}

}  // namespace

void order_moves(const chess::Position& position, chess::MoveList& moves,
                 const MoveOrderingState& state, int ply) {
    for (std::uint16_t index = 0; index < moves.size; ++index) {
        pick_next_move(position, moves, state, ply, index);
    }
}

void pick_next_move(const chess::Position& position, chess::MoveList& moves,
                    const MoveOrderingState& state, int ply,
                    std::uint16_t index) {
    if (index >= moves.size) {
        return;
    }

    auto best_index = index;
    auto best_score = move_order_score(position, moves.moves[index], state,
                                       ply);
    for (auto candidate = static_cast<std::uint16_t>(index + 1U);
         candidate < moves.size; ++candidate) {
        const auto score =
            move_order_score(position, moves.moves[candidate], state, ply);
        if (score > best_score) {
            best_index = candidate;
            best_score = score;
        }
    }
    if (best_index != index) {
        std::swap(moves.moves[index], moves.moves[best_index]);
    }
}

void record_quiet_cutoff(const chess::Position& position,
                         const chess::Move& move, int depth, int ply,
                         MoveOrderingState& state) {
    if (ply < kMaxMoveOrderingPly) {
        auto& killers = state.killers[static_cast<std::size_t>(ply)];
        if (!same_move(move, killers[0])) {
            killers[1] = killers[0];
            killers[0] = move;
        }
    }
    auto& history = state.history[chess::color_index(position.side_to_move())]
                                 [move.from][move.to];
    constexpr Score history_limit = 1'000'000;
    history = std::min(history_limit, history + depth * depth);
}

}  // namespace search
