#include "search/move_ordering.hpp"

#include <algorithm>
#include <optional>

#include "chess/bitboard.hpp"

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
    // A bounded one-recapture estimate, computed without copying the
    // position: after the capture, can the opponent recapture on `to`?
    // Equivalent to making the move and testing whether `to` is attacked by
    // the side then to move: `from` is vacated, `to` is occupied, and the
    // captured piece (on `to`, or behind it for en passant) is removed.
    const auto them = chess::opposite(position.side_to_move());
    auto captured_square = move.to;
    if (move.flag == chess::MoveFlag::EnPassant) {
        captured_square = chess::make_square(chess::file_of(move.to),
                                             chess::rank_of(move.from));
    }
    const auto occupied =
        (position.occupancy() & ~chess::square_bit(move.from) &
         ~chess::square_bit(captured_square)) |
        chess::square_bit(move.to);
    const auto gain = captured_value(position, move) + promotion_gain(move);
    if (!chess::is_square_attacked(position, move.to, them, occupied,
                                   chess::square_bit(captured_square))) {
        return gain;
    }
    return gain - move_values[static_cast<std::size_t>(
                      chess::piece_type(position.piece_at(move.from)))];
}

Score move_order_score(const chess::Position& position,
                       const chess::Move& move,
                       const MoveOrderingState& state, int ply,
                       ExchangeCache* cache, std::uint16_t slot) {
    if (state.hash_move && same_move(move, *state.hash_move)) {
        return 1'000'000'000;
    }
    if (is_capture(position, move)) {
        Score exchange = 0;
        if (cache != nullptr && cache->known[slot]) {
            exchange = cache->value[slot];
        } else {
            exchange = static_exchange_evaluation(position, move);
            if (cache != nullptr) {
                cache->value[slot] = exchange;
                cache->known[slot] = true;
            }
        }
        const int history = capture_history(position, move, state);
        if (exchange >= 0) {
            return 100'000'000 +
                   kCaptureVictimWeight * (captured_value(position, move) +
                                           promotion_gain(move)) +
                   history / SEARCH_PARAM(CaptHistOrderDivisor);
        }
        return -10'000'000 + exchange +
               history / (4 * SEARCH_PARAM(CaptHistOrderDivisor));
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
    return quiet_history(position, move, state);
}

std::size_t captured_type_index(const chess::Position& position,
                                const chess::Move& move) {
    if (move.flag == chess::MoveFlag::EnPassant) {
        return static_cast<std::size_t>(chess::PieceType::Pawn);
    }
    return static_cast<std::size_t>(
        chess::piece_type(position.piece_at(move.to)));
}

std::int16_t& capture_entry(CaptureHistory& history,
                            const chess::Position& position,
                            const chess::Move& move) {
    return history.table[static_cast<std::size_t>(position.piece_at(move.from))]
                        [move.to][captured_type_index(position, move)];
}

}  // namespace

int quiet_history(const chess::Position& position, const chess::Move& move,
                  const MoveOrderingState& state) noexcept {
    int score = 0;
    if (state.history != nullptr) {
        score = state.history->table[chess::color_index(
            position.side_to_move())][move.from][move.to];
    }
    const auto piece = static_cast<std::size_t>(position.piece_at(move.from));
    for (std::size_t index = 0; index < kContinuationPlies; ++index) {
        if (const auto* row = state.continuation[index]) {
            const int value = (*row)[piece][move.to];
            // The 4-ply continuation counts half.
            score += index == 2 ? value / 2 : value;
        }
    }
    return score;
}

int capture_history(const chess::Position& position, const chess::Move& move,
                    const MoveOrderingState& state) noexcept {
    if (state.capture_history == nullptr) {
        return 0;
    }
    return capture_entry(*state.capture_history, position, move);
}

void order_moves(const chess::Position& position, chess::MoveList& moves,
                 const MoveOrderingState& state, int ply) {
    for (std::uint16_t index = 0; index < moves.size; ++index) {
        pick_next_move(position, moves, state, ply, index, nullptr);
    }
}

Score pick_next_move(const chess::Position& position, chess::MoveList& moves,
                     const MoveOrderingState& state, int ply,
                     std::uint16_t index, ExchangeCache* cache) {
    if (index >= moves.size) {
        return 0;
    }

    auto best_index = index;
    auto best_score = move_order_score(position, moves.moves[index], state,
                                       ply, cache, index);
    for (auto candidate = static_cast<std::uint16_t>(index + 1U);
         candidate < moves.size; ++candidate) {
        const auto score = move_order_score(position, moves.moves[candidate],
                                            state, ply, cache, candidate);
        if (score > best_score) {
            best_index = candidate;
            best_score = score;
        }
    }
    if (best_index != index) {
        std::swap(moves.moves[index], moves.moves[best_index]);
        if (cache != nullptr) {
            std::swap(cache->value[index], cache->value[best_index]);
            std::swap(cache->known[index], cache->known[best_index]);
        }
    }
    return best_score;
}

Score see(const chess::Position& position, const chess::Move& move) {
    using chess::PieceType;
    constexpr std::array<PieceType, 6> order{
        PieceType::Pawn, PieceType::Knight, PieceType::Bishop,
        PieceType::Rook, PieceType::Queen, PieceType::King};
    // Exchange values: a king "captured" ends the sequence in the capturer's
    // favour, so a king never recaptures onto a defended square.
    constexpr Score kKingExchangeValue = 10'000;
    const auto exchange_value = [](PieceType type) {
        return type == PieceType::King
                   ? kKingExchangeValue
                   : move_values[static_cast<std::size_t>(type)];
    };
    std::array<Score, 32> gain{};
    int depth = 0;
    auto occupied = position.occupancy();
    auto side = position.side_to_move();
    // The piece standing on `to` after the capture (the promoted piece for a
    // promotion).
    Score on_square = move.promotion != PieceType::None
                          ? exchange_value(move.promotion)
                          : exchange_value(chess::piece_type(
                                position.piece_at(move.from)));
    gain[0] = captured_value(position, move) + promotion_gain(move);
    occupied &= ~chess::square_bit(move.from);
    if (move.flag == chess::MoveFlag::EnPassant) {
        occupied &= ~chess::square_bit(chess::make_square(
            chess::file_of(move.to), chess::rank_of(move.from)));
    }
    chess::Bitboard used = chess::square_bit(move.from);
    side = chess::opposite(side);
    while (depth + 1 < static_cast<int>(gain.size())) {
        // Least valuable attacker of `side` that still sees `move.to`.
        std::optional<chess::Square> attacker;
        PieceType attacker_type = PieceType::None;
        for (const auto type : order) {
            auto candidates = position.pieces(side, type) & occupied & ~used;
            while (candidates != 0) {
                const auto from = chess::pop_lsb(candidates);
                // Test this one piece: exclude all other candidate attackers.
                const auto others =
                    (occupied & ~used) & ~chess::square_bit(from);
                if (chess::is_square_attacked(position, move.to, side,
                                              occupied, others | used)) {
                    attacker = from;
                    attacker_type = type;
                    break;
                }
            }
            if (attacker) {
                break;
            }
        }
        if (!attacker) {
            break;
        }
        ++depth;
        gain[static_cast<std::size_t>(depth)] =
            on_square - gain[static_cast<std::size_t>(depth - 1)];
        on_square = exchange_value(attacker_type);
        occupied &= ~chess::square_bit(*attacker);
        used |= chess::square_bit(*attacker);
        side = chess::opposite(side);
    }
    while (depth > 0) {
        gain[static_cast<std::size_t>(depth - 1)] =
            -std::max(-gain[static_cast<std::size_t>(depth - 1)],
                      gain[static_cast<std::size_t>(depth)]);
        --depth;
    }
    return gain[0];
}

void record_quiet_cutoff(const chess::Position& position,
                         const chess::Move& move, int depth, int ply,
                         MoveOrderingState& state,
                         const chess::Move* searched_quiets,
                         int searched_quiet_count) {
    if (ply < kMaxMoveOrderingPly) {
        auto& killers = state.killers[static_cast<std::size_t>(ply)];
        if (!same_move(move, killers[0])) {
            killers[1] = killers[0];
            killers[0] = move;
        }
    }
    if (state.history == nullptr) {
        return;
    }
    auto& table =
        state.history->table[chess::color_index(position.side_to_move())];
    const auto bonus = history_bonus(depth);
    const auto malus = history_malus(depth);
    const auto update = [&](const chess::Move& quiet, int amount) {
        apply_history_bonus(table[quiet.from][quiet.to], amount);
        const auto piece =
            static_cast<std::size_t>(position.piece_at(quiet.from));
        for (auto* row : state.continuation) {
            if (row != nullptr) {
                apply_history_bonus((*row)[piece][quiet.to], amount);
            }
        }
    };
    update(move, bonus);
    if constexpr (kHistoryMalus) {
        for (int index = 0; index < searched_quiet_count; ++index) {
            update(searched_quiets[index], -malus);
        }
    } else {
        (void)malus;
        (void)searched_quiets;
        (void)searched_quiet_count;
    }
}

void record_capture_cutoff(const chess::Position& position,
                           const chess::Move* cutoff, int depth,
                           MoveOrderingState& state,
                           const chess::Move* searched_captures,
                           int searched_capture_count) {
    if (state.capture_history == nullptr) {
        return;
    }
    const auto bonus = history_bonus(depth);
    const auto malus = history_malus(depth);
    if (cutoff != nullptr) {
        apply_history_bonus(
            capture_entry(*state.capture_history, position, *cutoff), bonus);
    }
    for (int index = 0; index < searched_capture_count; ++index) {
        apply_history_bonus(capture_entry(*state.capture_history, position,
                                          searched_captures[index]),
                            -malus);
    }
}

void ButterflyHistory::clear() noexcept {
    for (auto& side : table) {
        for (auto& from : side) {
            from.fill(0);
        }
    }
}

void ButterflyHistory::age() noexcept {
    for (auto& side : table) {
        for (auto& from : side) {
            for (auto& entry : from) {
                entry = static_cast<std::int16_t>(entry / 2);
            }
        }
    }
}

}  // namespace search

namespace search {

void ContinuationHistory::clear() noexcept {
    for (auto& piece : table) {
        for (auto& row : piece) {
            for (auto& entries : row) {
                entries.fill(0);
            }
        }
    }
}

void ContinuationHistory::age() noexcept {
    for (auto& piece : table) {
        for (auto& row : piece) {
            for (auto& entries : row) {
                for (auto& entry : entries) {
                    entry = static_cast<std::int16_t>(entry / 2);
                }
            }
        }
    }
}

void CaptureHistory::clear() noexcept {
    for (auto& piece : table) {
        for (auto& to : piece) {
            to.fill(0);
        }
    }
}

void CaptureHistory::age() noexcept {
    for (auto& piece : table) {
        for (auto& to : piece) {
            for (auto& entry : to) {
                entry = static_cast<std::int16_t>(entry / 2);
            }
        }
    }
}

}  // namespace search
