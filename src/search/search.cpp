#include "search/search.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "chess/movegen.hpp"
#include "chess/zobrist.hpp"
#include "nnue/accumulator.hpp"
#include "search/move_ordering.hpp"

// Compile-time A/B switch. 1: negamax searches a legal TT move first, then
// tactical moves that do not lose material, and generates quiet moves only
// when neither cut off. Node counts differ from 0 (the full-list search).
#ifndef CHESS_STAGED_MOVEGEN
#define CHESS_STAGED_MOVEGEN 0
#endif

namespace search {

namespace {

constexpr Score kInfinity = eval::kMateScore + 1000;
constexpr int kMaxSearchDepth = 64;
constexpr int kMaxPly = 128;
constexpr int kNullMoveReduction = 2;
constexpr Score kRazorMargin = 200;
constexpr Score kFutilityMargin = 100;
constexpr Score kReverseFutilityMargin = 120;
constexpr int kReverseFutilityDepth = 3;
constexpr Score kAspirationWindow = 16;
constexpr std::uint64_t kDeadlineCheckInterval = 1024;
// Lazy SMP: each thread adds its node count to the shared total in batches.
constexpr std::uint64_t kNodeFlushInterval = 1024;
// ponytail: bound quiescence extensions at eight plies; replace with
// repetition-aware extensions if baseline strength needs more horizon.
constexpr int kMaxQuiescencePly = 8;

using PrincipalVariation = std::array<chess::Move, kMaxPly>;

// Late-move reductions grow with log(depth) * log(move index).
std::array<std::array<int, 64>, 64> make_reductions() {
    std::array<std::array<int, 64>, 64> table{};
    for (int depth = 1; depth < 64; ++depth) {
        for (int index = 1; index < 64; ++index) {
            table[static_cast<std::size_t>(depth)]
                 [static_cast<std::size_t>(index)] = static_cast<int>(
                0.75 + std::log(depth) * std::log(index) / 2.25);
        }
    }
    return table;
}
const auto kReductions = make_reductions();

// How a search thread takes part in a Lazy SMP search. The default is the
// single-threaded search: private node counting, and a mid-search NNUE
// failure clears the (unshared) TT.
struct ThreadSetup {
    // Shared node total; null in single-threaded searches.
    std::atomic<std::uint64_t>* shared_nodes = nullptr;
    // 0 is the main thread; helpers (1..) skip some depths.
    std::size_t helper_index = 0;
    // This thread's quiet-move history, owned by SearchStorage and kept
    // across searches; null gives the search a fresh private table.
    ButterflyHistory* history = nullptr;
};

// Depth-skipping pattern for helper threads (the classic Lazy SMP tables):
// helper i searches depth d unless ((d + phase) / size) is odd, so helpers
// spread across neighbouring depths instead of duplicating the main thread.
constexpr std::array<int, 20> kSkipSize{1, 1, 2, 2, 2, 2, 3, 3, 3, 3,
                                        3, 3, 4, 4, 4, 4, 4, 4, 4, 4};
constexpr std::array<int, 20> kSkipPhase{0, 1, 0, 1, 2, 3, 0, 1, 2, 3,
                                         4, 5, 0, 1, 2, 3, 4, 5, 6, 7};

bool helper_skips_depth(std::size_t helper_index, int depth) {
    if (helper_index == 0) {
        return false;
    }
    const auto slot = (helper_index - 1U) % kSkipSize.size();
    return ((depth + kSkipPhase[slot]) / kSkipSize[slot]) % 2 != 0;
}

struct SearchContext {
    const SearchLimits& limits;
    TranspositionTable* transposition_table;
    const eval::Evaluator* evaluator;
    std::uint64_t nodes = 0;
    std::uint32_t pvs_researches = 0;
    std::uint32_t aspiration_researches = 0;
    std::uint32_t null_move_cutoffs = 0;
    std::uint32_t lmr_reductions = 0;
    std::uint32_t futility_prunes = 0;
    std::uint32_t razor_prunes = 0;
    std::uint64_t quiescence_nodes = 0;
    std::uint64_t quiescence_in_check_nodes = 0;
    int max_quiescence_ply = 0;
    int max_ply = 0;
    bool stopped = false;
    bool nnue_failure_seen = false;
    std::optional<std::chrono::steady_clock::time_point> deadline;
    MoveOrderingState move_ordering{};
    std::array<PrincipalVariation, kMaxPly> pv_table{};
    std::array<int, kMaxPly> pv_lengths{};
    std::array<chess::StateInfo, kMaxPly> move_states{};
    // Owned by SearchStorage; null for classical, rebuild-reference, and
    // failed-NNUE searches.
    nnue::Accumulator* accumulator = nullptr;
    std::atomic<std::uint64_t>* shared_nodes = nullptr;
    std::uint64_t flushed_nodes = 0;

    SearchContext(const SearchLimits& search_limits,
                  TranspositionTable* table,
                  const eval::Evaluator* selected_evaluator,
                  nnue::Accumulator* search_accumulator,
                  const ThreadSetup& setup = {})
        : limits(search_limits), transposition_table(table),
          evaluator(selected_evaluator), shared_nodes(setup.shared_nodes) {
        move_ordering.history = setup.history;
        if (evaluator != nullptr && evaluator->nnue_failed()) {
            nnue_failure_seen = true;
        } else if (search_accumulator != nullptr && evaluator != nullptr &&
                   evaluator->uses_nnue()) {
            accumulator = search_accumulator;
        }
        if (limits.move_time) {
            deadline = std::chrono::steady_clock::now() + *limits.move_time;
        }
    }

    bool limit_reached() {
        if (stopped) {
            return true;
        }
        if (limits.stop && limits.stop->load(std::memory_order_relaxed)) {
            stopped = true;
            return true;
        }
        if (limits.nodes && total_nodes() >= *limits.nodes) {
            stopped = true;
            return true;
        }
        if (deadline &&
            (nodes == 0U || nodes % kDeadlineCheckInterval == 0U) &&
            std::chrono::steady_clock::now() >= *deadline) {
            stopped = true;
            return true;
        }
        return false;
    }

    bool enter_node() {
        if (limit_reached()) {
            return false;
        }
        ++nodes;
        if (shared_nodes != nullptr &&
            nodes - flushed_nodes >= kNodeFlushInterval) {
            flush_nodes();
        }
        return true;
    }

    // This thread's nodes in single-threaded searches; the approximate total
    // over all threads in a Lazy SMP search.
    std::uint64_t total_nodes() const {
        if (shared_nodes == nullptr) {
            return nodes;
        }
        return shared_nodes->load(std::memory_order_relaxed) +
               (nodes - flushed_nodes);
    }

    void flush_nodes() {
        if (shared_nodes != nullptr && nodes != flushed_nodes) {
            shared_nodes->fetch_add(nodes - flushed_nodes,
                                    std::memory_order_relaxed);
            flushed_nodes = nodes;
        }
    }
};

Score evaluate_fast(const chess::Position& position, SearchContext& context) {
    if (context.evaluator == nullptr) {
        return eval::evaluate_classical_fast(position);
    }
    const auto score = context.evaluator->evaluate_fast(
        position, context.accumulator);
    if (!context.nnue_failure_seen && context.evaluator->nnue_failed()) {
        // The NNUE session failed mid-search; every later evaluation is
        // classical. Drop scores cached under the NNUE contract so the rest
        // of this search (and later searches) cannot reuse them.
        context.nnue_failure_seen = true;
        context.accumulator = nullptr;
        if (context.shared_nodes != nullptr) {
            // Lazy SMP: the table is shared, so it cannot be cleared while
            // other threads use it. This thread stops using it; the
            // controller clears it after joining every thread.
            context.transposition_table = nullptr;
        } else if (context.transposition_table != nullptr) {
            context.transposition_table->clear();
        }
    }
    return score;
}

void make_search_move(chess::Position& position, chess::Move move,
                      chess::StateInfo& state, SearchContext& context) {
    chess::make_move(position, move, state);
    if (context.accumulator) {
        context.accumulator->update(position, move, state);
    }
}

void unmake_search_move(chess::Position& position, chess::Move move,
                        const chess::StateInfo& state, SearchContext& context) {
    chess::unmake_move(position, move, state);
    if (context.accumulator) {
        context.accumulator->restore(position, move, state);
    }
}

bool is_capture(const chess::Position& position, const chess::Move& move) {
    return move.flag == chess::MoveFlag::EnPassant ||
           position.piece_at(move.to) != chess::Piece::Empty;
}

bool tt_reuse_allowed(const chess::Position& position) {
    // Repetition is checked before TT probing. The halfmove clock is not part
    // of the Zobrist key, so avoid reusing scores at the 50-move threshold.
    return position.halfmove_clock() < chess::kFiftyMoveRuleHalfmoves;
}

bool has_non_pawn_material(const chess::Position& position) {
    const auto side = position.side_to_move();
    return position.pieces(side, chess::PieceType::Knight) != 0U ||
           position.pieces(side, chess::PieceType::Bishop) != 0U ||
           position.pieces(side, chess::PieceType::Rook) != 0U ||
           position.pieces(side, chess::PieceType::Queen) != 0U;
}

struct NullMoveState {
    chess::Color side_to_move;
    std::optional<chess::Square> en_passant_square;
    std::uint64_t key;
};

void make_null_move(chess::Position& position, NullMoveState& state) {
    state.side_to_move = position.side_to_move();
    state.en_passant_square = position.en_passant_square();
    state.key = position.key();
    auto key = state.key;
    const auto& keys = chess::zobrist_keys();
    if (state.en_passant_square) {
        key ^= keys.en_passant_file[
            chess::file_of(*state.en_passant_square)];
    }
    key ^= keys.side_to_move;
    position.set_en_passant_square(std::nullopt);
    position.set_side_to_move(chess::opposite(position.side_to_move()));
    position.set_key(key);
}

void unmake_null_move(chess::Position& position, const NullMoveState& state) {
    position.set_side_to_move(state.side_to_move);
    position.set_en_passant_square(state.en_passant_square);
    position.set_key(state.key);
}

Score terminal_score(const chess::Position& position,
                     const chess::MoveList& moves, int ply) {
    if (moves.size != 0) {
        return 0;
    }
    if (!position.in_check(position.side_to_move())) {
        return 0;
    }
    return -eval::kMateScore + ply;
}

bool same_move(const chess::Move& lhs, const chess::Move& rhs) {
    return lhs.from == rhs.from && lhs.to == rhs.to &&
           lhs.promotion == rhs.promotion && lhs.flag == rhs.flag;
}

void reconstruct_tt_pv(const chess::Position& root, chess::Move first_move,
                       int max_length, TranspositionTable* table,
                       PrincipalVariation& pv, int& pv_length) {
    if (table == nullptr || max_length <= 0) {
        return;
    }

    auto position = root.copy_without_history();
    auto move = first_move;
    for (int depth = 0; depth < max_length; ++depth) {
        const auto legal_moves = chess::generate_legal_moves(position);
        bool found_move = false;
        for (std::uint16_t index = 0; index < legal_moves.size; ++index) {
            if (same_move(legal_moves.moves[index], move)) {
                found_move = true;
                break;
            }
        }
        if (!found_move) {
            break;
        }

        pv[static_cast<std::size_t>(pv_length++)] = move;
        chess::StateInfo state;
        chess::make_move(position, move, state);
        if (depth + 1 >= max_length) {
            break;
        }

        const auto entry = table->probe(position.key());
        if (!entry || entry->depth < max_length - depth - 1) {
            break;
        }
        move = entry->best_move;
    }
}

Score quiescence(chess::Position& position, Score alpha, Score beta, int ply,
                 int quiescence_ply, SearchContext& context,
                 PrincipalVariation& pv,
                 int& pv_length);

Score negamax(chess::Position& position, int depth, Score alpha, Score beta,
              int ply, SearchContext& context, PrincipalVariation& pv,
              int& pv_length, bool allow_null_move = true) {
    pv_length = 0;
    if (depth <= 0 || ply >= kMaxPly - 1) {
        return quiescence(position, alpha, beta, ply, 0, context, pv,
                          pv_length);
    }
    if (!context.enter_node()) {
        return 0;
    }
    context.max_ply = std::max(context.max_ply, ply);

    // Mate-distance pruning: no line from here can be better than mating
    // next move or worse than being mated now. Applied before alpha_original
    // is captured, so TT bounds describe the narrowed window.
    alpha = std::max(alpha, -eval::kMateScore + ply);
    beta = std::min(beta, eval::kMateScore - ply - 1);
    if (alpha >= beta) {
        return alpha;
    }

    // Draws that need no move list. A repeated position had a move played
    // from it, and insufficient material cannot be checkmate, so neither can
    // hide a terminal score.
    if (chess::is_threefold_repetition(position)) {
        return 0;
    }
    if (eval::is_insufficient_material(position)) {
        return 0;
    }
    if (position.halfmove_clock() >= chess::kFiftyMoveRuleHalfmoves) {
        // Checkmate delivered on the move reaching 100 halfmoves still wins.
        const auto fifty_moves = chess::generate_legal_moves(position);
        return fifty_moves.size == 0 ? terminal_score(position, fifty_moves, ply)
                                     : 0;
    }

    const auto alpha_original = alpha;
    const bool pv_node = beta - alpha > 1;
    std::optional<chess::Move> hash_move;
    if (context.transposition_table != nullptr &&
        tt_reuse_allowed(position)) {
        const auto entry = context.transposition_table->probe(position.key());
        if (entry) {
            hash_move = entry->best_move;
            if (entry->depth >= depth) {
                const auto score = score_from_tt(entry->score, ply);
                if (!pv_node && (entry->bound == Bound::Exact ||
                                 (entry->bound == Bound::Lower &&
                                  score >= beta) ||
                                 (entry->bound == Bound::Upper &&
                                  score <= alpha))) {
                    return score;
                }
            }
        }
    }
    // Generated after the TT probe so hash cutoffs skip move generation.
    // Positions without legal moves are never stored, so a cutoff cannot
    // mask a terminal score.
#if CHESS_STAGED_MOVEGEN
    // A legal TT move proves a legal move exists; otherwise tactical moves
    // are generated, and quiet moves only when there is no tactical one.
    const bool hash_move_legal =
        hash_move && chess::is_legal_move(position, *hash_move);
    chess::MoveList moves;
    chess::MoveList quiet_moves;
    bool tactical_generated = false;
    bool quiets_generated = false;
    if (!hash_move_legal) {
        moves = chess::generate_legal_tactical_moves(position);
        tactical_generated = true;
        if (moves.size == 0) {
            quiet_moves = chess::generate_legal_quiet_moves(position);
            quiets_generated = true;
            if (quiet_moves.size == 0) {
                return terminal_score(position, quiet_moves, ply);
            }
        }
    }
#else
    auto moves = chess::generate_legal_moves(position);
    if (moves.size == 0) {
        return terminal_score(position, moves, ply);
    }
#endif
    const bool in_check = position.in_check(position.side_to_move());
    Score static_eval = 0;
    bool have_static_eval = false;
    if (allow_null_move && depth >= 3 && !pv_node &&
        beta < eval::kMateScore - kMaxPly &&
        !in_check &&
        has_non_pawn_material(position)) {
        NullMoveState null_state{};
        make_null_move(position, null_state);
        auto& null_pv =
            context.pv_table[static_cast<std::size_t>(ply + 1)];
        auto& null_pv_length =
            context.pv_lengths[static_cast<std::size_t>(ply + 1)];
        // Deeper nodes reduce the null-move search more; a depth below 1
        // falls through to quiescence.
        const int null_reduction = kNullMoveReduction + depth / 4;
        const auto null_score = -negamax(
            position, depth - 1 - null_reduction, -beta, -beta + 1,
            ply + 1, context, null_pv, null_pv_length, false);
        unmake_null_move(position, null_state);
        if (context.stopped) {
            return 0;
        }
        if (null_score >= beta) {
            ++context.null_move_cutoffs;
            return beta;
        }
    }
    // Reverse futility: at shallow non-PV nodes, a static eval far above
    // beta is returned without searching.
    if (!pv_node && !in_check && depth <= kReverseFutilityDepth && ply > 1 &&
        beta < eval::kMateScore - kMaxPly) {
        if (!have_static_eval) {
            static_eval = evaluate_fast(position, context);
            have_static_eval = true;
        }
        if (static_eval - kReverseFutilityMargin * depth >= beta) {
            return static_eval;
        }
    }
    // Heuristic pruning is limited to non-PV shallow non-root nodes. PV nodes
    // and the first two plies always search every candidate, and razoring first
    // searches tactical moves in quiescence.
    if (!pv_node && !in_check && depth <= 2 && ply > 1) {
        if (!have_static_eval) {
            static_eval = evaluate_fast(position, context);
            have_static_eval = true;
        }
        if (static_eval + kRazorMargin * depth <= alpha) {
            auto& razor_pv =
                context.pv_table[static_cast<std::size_t>(ply + 1)];
            auto& razor_length =
                context.pv_lengths[static_cast<std::size_t>(ply + 1)];
            const auto razor_score =
                quiescence(position, alpha, beta, ply, 0, context,
                            razor_pv, razor_length);
            if (context.stopped) {
                return 0;
            }
            if (razor_score <= alpha) {
                ++context.razor_prunes;
                return razor_score;
            }
        }
    }

    context.move_ordering.hash_move = hash_move;

    Score best_score = -kInfinity;
    chess::Move best_move{};
    bool found_move = false;
#if CHESS_STAGED_MOVEGEN
    // `index` counts moves taken from every stage (pruned ones included), as
    // the full-list loop's index does. search_move returns true when the
    // node is finished: a beta cutoff or a stop.
    std::uint16_t index = 0;
    const auto search_move = [&](const chess::Move move) -> bool {
        const auto move_index = index++;
        const auto quiet = !is_capture(position, move) &&
                           move.promotion == chess::PieceType::None;
        const bool reducible =
            quiet && !in_check && depth >= 3 && move_index >= 3;
        int reduction = 0;
        if (reducible) {
            reduction = kReductions[static_cast<std::size_t>(
                std::min(depth, 63))][std::min<std::size_t>(move_index, 63U)];
            if (pv_node) {
                reduction -= 1;
            }
            reduction = std::clamp(reduction, 0, depth - 2);
        }
        const bool reduced = reduction > 0;
        if (have_static_eval && quiet && depth <= 2 &&
            static_eval + kFutilityMargin * depth <= alpha &&
            !chess::gives_check(position, move)) {
            ++context.futility_prunes;
            return false;
        }
        auto& state = context.move_states[static_cast<std::size_t>(ply)];
        make_search_move(position, move, state, context);
        auto& child_pv =
            context.pv_table[static_cast<std::size_t>(ply + 1)];
        auto& child_length =
            context.pv_lengths[static_cast<std::size_t>(ply + 1)];
        Score score = 0;
        if (move_index == 0) {
            score = -negamax(position, depth - 1, -beta, -alpha, ply + 1,
                             context, child_pv, child_length);
        } else {
            const auto reduced_depth = depth - 1 - reduction;
            if (reduced) {
                ++context.lmr_reductions;
            }
            score = -negamax(position, reduced_depth, -alpha - 1, -alpha,
                             ply + 1, context, child_pv, child_length);
            if (score > alpha && (reduced || score < beta)) {
                ++context.pvs_researches;
                score = -negamax(position, depth - 1, -beta, -alpha,
                                 ply + 1, context, child_pv, child_length);
            }
        }
        unmake_search_move(position, move, state, context);

        if (context.stopped) {
            return true;
        }
        if (!found_move || score > best_score) {
            best_score = score;
            best_move = move;
            found_move = true;
        }
        if (score > alpha) {
            alpha = score;
            pv[0] = move;
            const auto available = kMaxPly - 1;
            const auto copied = std::min(child_length, available);
            for (int child_index = 0; child_index < copied; ++child_index) {
                pv[static_cast<std::size_t>(child_index + 1)] =
                    child_pv[static_cast<std::size_t>(child_index)];
            }
            pv_length = copied + 1;
        }
        if (alpha >= beta) {
            if (quiet) {
                record_quiet_cutoff(position, move, depth, ply,
                                    context.move_ordering);
            }
            return true;
        }
        return false;
    };

    // Stage 1: the TT move.
    bool done = hash_move_legal && search_move(*hash_move);
    // Stage 2: tactical moves in ordering-score order while they do not
    // lose material (losing captures order below quiet moves).
    std::uint16_t next = 0;
    if (!done) {
        if (!tactical_generated) {
            moves = chess::generate_legal_tactical_moves(position);
        }
        if (hash_move_legal) {
            std::uint16_t kept = 0;
            for (std::uint16_t i = 0; i < moves.size; ++i) {
                if (!same_move(moves.moves[i], *hash_move)) {
                    moves.moves[kept++] = moves.moves[i];
                }
            }
            moves.size = kept;
        }
        ExchangeCache exchange_cache;
        for (; next < moves.size; ++next) {
            context.move_ordering.hash_move = hash_move;
            if (pick_next_move(position, moves, context.move_ordering, ply,
                               next, &exchange_cache) < 0) {
                break;
            }
            if (search_move(moves.moves[next])) {
                done = true;
                break;
            }
        }
    }
    // Stage 3: the remaining (losing) tactical moves and the quiet moves.
    if (!done) {
        if (!quiets_generated) {
            quiet_moves = chess::generate_legal_quiet_moves(position);
        }
        chess::MoveList rest;
        for (std::uint16_t i = next; i < moves.size; ++i) {
            rest.moves[rest.size++] = moves.moves[i];
        }
        for (std::uint16_t i = 0; i < quiet_moves.size; ++i) {
            if (!hash_move_legal || !same_move(quiet_moves.moves[i], *hash_move)) {
                rest.moves[rest.size++] = quiet_moves.moves[i];
            }
        }
        ExchangeCache exchange_cache;
        for (std::uint16_t i = 0; i < rest.size; ++i) {
            context.move_ordering.hash_move = hash_move;
            pick_next_move(position, rest, context.move_ordering, ply, i,
                           &exchange_cache);
            if (search_move(rest.moves[i])) {
                break;
            }
        }
    }
    if (context.stopped) {
        return 0;
    }
#else
    ExchangeCache exchange_cache;
    // Quiet moves searched so far at this node (history malus on a cutoff).
    std::array<chess::Move, 64> searched_quiets;
    int searched_quiet_count = 0;
    for (std::uint16_t index = 0; index < moves.size; ++index) {
        context.move_ordering.hash_move = hash_move;
        pick_next_move(position, moves, context.move_ordering, ply, index,
                       &exchange_cache);
        const auto move = moves.moves[index];
        const auto quiet = !is_capture(position, move) &&
                           move.promotion == chess::PieceType::None;
        const bool reducible = quiet && !in_check && depth >= 3 && index >= 3;
        int reduction = 0;
        if (reducible) {
            reduction = kReductions[static_cast<std::size_t>(
                std::min(depth, 63))][std::min<std::size_t>(index, 63U)];
            if (pv_node) {
                reduction -= 1;
            }
            reduction = std::clamp(reduction, 0, depth - 2);
        }
        const bool reduced = reduction > 0;
        // Same pruning decision as before, but tested before making the
        // move: the cheap score test runs first, and gives_check only for
        // moves that would otherwise be pruned.
        // depth <= 2 keeps futility where it was before reverse futility
        // started computing the static eval at depth 3.
        if (have_static_eval && quiet && depth <= 2 &&
            static_eval + kFutilityMargin * depth <= alpha &&
            !chess::gives_check(position, move)) {
            ++context.futility_prunes;
            continue;
        }
        auto& state = context.move_states[static_cast<std::size_t>(ply)];
        make_search_move(position, move, state, context);
        auto& child_pv =
            context.pv_table[static_cast<std::size_t>(ply + 1)];
        auto& child_length =
            context.pv_lengths[static_cast<std::size_t>(ply + 1)];
        Score score = 0;
        if (index == 0) {
            score = -negamax(position, depth - 1, -beta, -alpha, ply + 1,
                             context, child_pv, child_length);
        } else {
            const auto reduced_depth = depth - 1 - reduction;
            if (reduced) {
                ++context.lmr_reductions;
            }
            score = -negamax(position, reduced_depth, -alpha - 1, -alpha,
                             ply + 1, context, child_pv, child_length);
            if (score > alpha && (reduced || score < beta)) {
                ++context.pvs_researches;
                score = -negamax(position, depth - 1, -beta, -alpha,
                                 ply + 1, context, child_pv, child_length);
            }
        }
        unmake_search_move(position, move, state, context);

        if (context.stopped) {
            return 0;
        }
        if (!found_move || score > best_score) {
            best_score = score;
            best_move = move;
            found_move = true;
        }
        if (score > alpha) {
            alpha = score;
            pv[0] = move;
            const auto available = kMaxPly - 1;
            const auto copied = std::min(child_length, available);
            for (int child_index = 0; child_index < copied; ++child_index) {
                pv[static_cast<std::size_t>(child_index + 1)] =
                    child_pv[static_cast<std::size_t>(child_index)];
            }
            pv_length = copied + 1;
        }
        if (alpha >= beta) {
            if (quiet) {
                record_quiet_cutoff(position, move, depth, ply,
                                    context.move_ordering,
                                    searched_quiets.data(),
                                    searched_quiet_count);
            }
            break;
        }
        if (quiet && searched_quiet_count <
                         static_cast<int>(searched_quiets.size())) {
            searched_quiets[static_cast<std::size_t>(searched_quiet_count++)] =
                move;
        }
    }
#endif
    if (found_move && context.transposition_table != nullptr &&
        tt_reuse_allowed(position)) {
        const auto bound = best_score <= alpha_original
                               ? Bound::Upper
                               : (best_score >= beta ? Bound::Lower
                                                     : Bound::Exact);
        context.transposition_table->store(
            TTEntry{position.key(), best_move, score_to_tt(best_score, ply),
                    static_cast<std::int16_t>(depth), bound, 0});
    }
    return found_move ? best_score : (have_static_eval ? static_eval : 0);
}

Score quiescence(chess::Position& position, Score alpha, Score beta, int ply,
                 int quiescence_ply, SearchContext& context,
                 PrincipalVariation& pv,
                 int& pv_length) {
    pv_length = 0;
    if (!context.enter_node()) {
        return 0;
    }
    ++context.quiescence_nodes;
    context.max_ply = std::max(context.max_ply, ply);
    context.max_quiescence_ply =
        std::max(context.max_quiescence_ply, quiescence_ply);

    const auto side = position.side_to_move();
    const bool in_check = position.in_check(side);
    if (in_check) {
        ++context.quiescence_in_check_nodes;
    }
    // Draws that need no move list (neither can hide a checkmate; see
    // negamax).
    if (chess::is_threefold_repetition(position)) {
        return 0;
    }
    if (eval::is_insufficient_material(position)) {
        return 0;
    }

    // TT probe before move generation. Only positions with legal moves are
    // stored, so a cutoff cannot mask a terminal score; tt_reuse_allowed
    // excludes the fifty-move threshold.
    const auto alpha_original = alpha;
    const bool use_tt = context.transposition_table != nullptr &&
                        tt_reuse_allowed(position);
    std::optional<chess::Move> hash_move;
    if (use_tt) {
        if (const auto entry =
                context.transposition_table->probe(position.key())) {
            const auto score = score_from_tt(entry->score, ply);
            // Every stored depth (>= 0) covers a quiescence search.
            if (beta - alpha == 1 &&
                (entry->bound == Bound::Exact ||
                 (entry->bound == Bound::Lower && score >= beta) ||
                 (entry->bound == Bound::Upper && score <= alpha))) {
                return score;
            }
            if (entry->best_move.from != entry->best_move.to) {
                hash_move = entry->best_move;
            }
        }
    }

    // One generation pass: it reports whether any legal move exists (for the
    // terminal test) and returns the full legal list when in check.
    bool has_legal_moves = false;
    // Quiet checking moves only at the first quiescence ply: chaining
    // check -> evasion -> check explodes in heavy-queen positions.
    auto moves = chess::generate_quiescence_moves(position, has_legal_moves,
                                                  quiescence_ply == 0);
    if (!has_legal_moves) {
        return in_check ? -eval::kMateScore + ply : 0;
    }
    if (position.halfmove_clock() >= chess::kFiftyMoveRuleHalfmoves) {
        return 0;
    }
    if (hash_move) {
        // Trust the hash move only if it is in this quiescence list, and
        // (out of check) only as a capture or promotion.
        bool usable = false;
        for (std::uint16_t index = 0; index < moves.size; ++index) {
            if (same_move(moves.moves[index], *hash_move)) {
                usable = in_check || is_capture(position, *hash_move) ||
                         hash_move->promotion != chess::PieceType::None;
                break;
            }
        }
        if (!usable) {
            hash_move.reset();
        }
    }

    if (ply >= kMaxPly - 1) {
        return evaluate_fast(position, context);
    }
    if (quiescence_ply >= kMaxQuiescencePly && !in_check) {
        return evaluate_fast(position, context);
    }

    Score best_score = -kInfinity;
    bool found_move = false;
    chess::Move best_move{};
    if (!in_check) {
        const auto stand_pat = evaluate_fast(position, context);
        if (stand_pat >= beta) {
            if (use_tt && context.transposition_table != nullptr) {
                context.transposition_table->store(
                    TTEntry{position.key(), chess::Move{},
                            score_to_tt(stand_pat, ply), 0, Bound::Lower, 0});
            }
            return stand_pat;
        }
        if (stand_pat > alpha) {
            alpha = stand_pat;
        }
        best_score = stand_pat;
        found_move = true;
    }

    context.move_ordering.hash_move = hash_move;
    ExchangeCache exchange_cache;
    for (std::uint16_t index = 0; index < moves.size; ++index) {
        context.move_ordering.hash_move = hash_move;
        pick_next_move(position, moves, context.move_ordering, ply, index,
                       &exchange_cache);
        const auto move = moves.moves[index];
        // Skip captures that lose material by swap-list SEE. Promotions and
        // quiet checking moves (first quiescence ply only) are never skipped, and nothing is skipped in
        // check (every evasion is searched).
        if (!in_check && move.promotion == chess::PieceType::None &&
            is_capture(position, move) && see(position, move) < 0) {
            continue;
        }
        auto& state = context.move_states[static_cast<std::size_t>(ply)];
        make_search_move(position, move, state, context);

        auto& child_pv =
            context.pv_table[static_cast<std::size_t>(ply + 1)];
        auto& child_length =
            context.pv_lengths[static_cast<std::size_t>(ply + 1)];
        const auto score =
            -quiescence(position, -beta, -alpha, ply + 1,
                        quiescence_ply + 1, context, child_pv, child_length);
        unmake_search_move(position, move, state, context);
        if (context.stopped) {
            return 0;
        }
        if (!found_move || score > best_score) {
            best_score = score;
            found_move = true;
        }
        if (score > alpha) {
            alpha = score;
            best_move = move;
            pv[0] = move;
            const auto available = kMaxPly - 1;
            const auto copied = std::min(child_length, available);
            for (int child_index = 0; child_index < copied; ++child_index) {
                pv[static_cast<std::size_t>(child_index + 1)] =
                    child_pv[static_cast<std::size_t>(child_index)];
            }
            pv_length = copied + 1;
        }
        if (alpha >= beta) {
            break;
        }
    }
    // A Lazy SMP thread drops the shared table after an NNUE failure.
    if (found_move && use_tt && context.transposition_table != nullptr) {
        // Depth 0: every negamax store (depth >= 1) supersedes it. best_move
        // stays null unless a move raised alpha; store() then keeps the old.
        const auto bound = best_score <= alpha_original
                               ? Bound::Upper
                               : (best_score >= beta ? Bound::Lower
                                                     : Bound::Exact);
        context.transposition_table->store(
            TTEntry{position.key(), best_move, score_to_tt(best_score, ply), 0,
                    bound, 0});
    }
    return found_move ? best_score : alpha;
}

bool search_root(chess::Position& position, const chess::MoveList& root_moves,
                 int depth, Score alpha, Score beta, SearchContext& context,
                 chess::Move& best_move, Score& best_score,
                 PrincipalVariation& best_pv, int& best_pv_length,
                 std::optional<chess::Move> hash_move,
                 bool& partial_improved) {
    partial_improved = false;
    if (!context.enter_node()) {
        return false;
    }

    auto moves = root_moves;
    // Keep a tie preference independent of the carried hint. Use the normal
    // root ordering (captures/history), not the raw move-generation order.
    auto canonical_moves = root_moves;
    context.move_ordering.hash_move = std::nullopt;
    order_moves(position, canonical_moves, context.move_ordering, 0);
    const auto rank = [&](const chess::Move& move) {
        for (std::uint16_t index = 0; index < canonical_moves.size; ++index) {
            if (same_move(move, canonical_moves.moves[index])) {
                return index;
            }
        }
        return canonical_moves.size;
    };
    const auto original_alpha = alpha;
    context.move_ordering.hash_move = hash_move;
    Score iteration_score = -kInfinity;
    bool found_move = false;
    for (std::uint16_t index = 0; index < moves.size; ++index) {
        context.move_ordering.hash_move = hash_move;
        pick_next_move(position, moves, context.move_ordering, 0, index);
        const auto move = moves.moves[index];
        const bool prefer_tie = found_move && rank(move) < rank(best_move);
        auto& state = context.move_states[0];
        make_search_move(position, move, state, context);
        auto& child_pv = context.pv_table[1];
        auto& child_length = context.pv_lengths[1];
        Score score = 0;
        if (index == 0) {
            score = -negamax(position, depth - 1, -beta, -alpha, 1,
                             context, child_pv, child_length);
        } else {
            score = -negamax(position, depth - 1, -alpha - 1, -alpha, 1,
                             context, child_pv, child_length);
            if (score > alpha && score < beta) {
                ++context.pvs_researches;
                score = -negamax(position, depth - 1, -beta, -alpha,
                                 1, context, child_pv, child_length);
            }
        }
        const bool resolve_tie = prefer_tie && score == iteration_score &&
                                 score > original_alpha && score < beta;
        if (!context.stopped && resolve_tie) {
            // A null-window fail-low can equal the leader without proving a
            // tie. First test the lower edge; only a verified contender needs
            // the original full window to obtain its score and complete PV.
            ++context.pvs_researches;
            score = -negamax(position, depth - 1, -iteration_score,
                             1 - iteration_score, 1,
                             context, child_pv, child_length);
            if (!context.stopped && score >= iteration_score) {
                ++context.pvs_researches;
                score = -negamax(position, depth - 1, -beta, -original_alpha, 1,
                                 context, child_pv, child_length);
            }
        }
        unmake_search_move(position, move, state, context);
        if (context.stopped) {
            // Moves completed before the stop keep their best-so-far result,
            // but only an exact or fail-high score proves a later move beat
            // the first one; two fail-low upper bounds do not.
            partial_improved = found_move && iteration_score > original_alpha &&
                               !same_move(best_move, moves.moves[0]);
            if (partial_improved) {
                best_score = iteration_score;
            }
            return false;
        }
        if (!found_move || score > iteration_score ||
            (score == iteration_score && resolve_tie)) {
            iteration_score = score;
            best_move = move;
            best_pv[0] = move;
            const auto available = kMaxPly - 1;
            const auto copied = std::min(child_length, available);
            for (int child_index = 0; child_index < copied; ++child_index) {
                best_pv[static_cast<std::size_t>(child_index + 1)] =
                    child_pv[static_cast<std::size_t>(child_index)];
            }
            best_pv_length = copied + 1;
            found_move = true;
        }
        if (score > alpha) {
            alpha = score;
        }
        if (alpha >= beta) {
            break;
        }
    }

    if (found_move) {
        best_score = iteration_score;
    }
    return found_move;
}

int maximum_depth(const SearchLimits& limits) {
    if (limits.depth) {
        return std::clamp(*limits.depth, 1, kMaxSearchDepth);
    }
    return limits.infinite || limits.nodes || limits.move_time
               ? kMaxSearchDepth
               : 1;
}

void iterate(chess::Position& position, const SearchLimits& limits,
             SearchResult& result, SearchContext& context,
             std::size_t helper_index,
             std::chrono::steady_clock::time_point search_start);

// slot: a preallocated place for the (large) context; null builds it on
// this thread's stack.
void run_search(chess::Position& position, const SearchLimits& limits,
                SearchResult& result, TranspositionTable* transposition_table,
                const eval::Evaluator* evaluator,
                nnue::Accumulator* accumulator, const ThreadSetup& setup = {},
                std::optional<SearchContext>* slot = nullptr) {
    result.best_move = {};
    result.score = 0;
    result.depth = 0;
    result.nodes = 0;
    result.pvs_researches = 0;
    result.aspiration_researches = 0;
    result.null_move_cutoffs = 0;
    result.lmr_reductions = 0;
    result.futility_prunes = 0;
    result.razor_prunes = 0;
    result.quiescence_nodes = 0;
    result.quiescence_in_check_nodes = 0;
    result.max_quiescence_ply = 0;
    result.max_ply = 0;
    result.principal_variation.clear();
    const auto search_start = std::chrono::steady_clock::now();
    if (setup.history == nullptr) {
        // Stateless search: a fresh table that lives for this search only.
        ButterflyHistory private_history{};
        auto private_setup = setup;
        private_setup.history = &private_history;
        run_search(position, limits, result, transposition_table, evaluator,
                   accumulator, private_setup, slot);
        return;
    }
    if (slot != nullptr) {
        auto& context = slot->emplace(limits, transposition_table, evaluator,
                                      accumulator, setup);
        iterate(position, limits, result, context, setup.helper_index,
                search_start);
        context.flush_nodes();
    } else {
        SearchContext context(limits, transposition_table, evaluator,
                              accumulator, setup);
        iterate(position, limits, result, context, setup.helper_index,
                search_start);
        context.flush_nodes();
    }
}

void iterate(chess::Position& position, const SearchLimits& limits,
             SearchResult& result, SearchContext& context,
             std::size_t helper_index,
             std::chrono::steady_clock::time_point search_start) {
    int stable_iterations = 0;
    position.reserve_history(
        position.history().size() + static_cast<std::size_t>(kMaxPly));
    if (context.accumulator) {
        context.accumulator->rebuild(position);
    }
    const auto root_moves = chess::generate_legal_moves(position);
    if (root_moves.size == 0) {
        result.score = position.in_check(position.side_to_move())
                           ? -eval::kMateScore
                           : 0;
        result.nodes = context.nodes;
        return;
    }

    result.best_move = root_moves.moves[0];
    if (position.halfmove_clock() >= chess::kFiftyMoveRuleHalfmoves) {
        result.score = 0;
        result.nodes = context.nodes;
        return;
    }
    if (chess::is_threefold_repetition(position)) {
        result.score = 0;
        result.nodes = context.nodes;
        return;
    }
    // Same exact draw as child search and full evaluation, decided before any
    // limit exit or static evaluation can report a network score.
    if (eval::is_insufficient_material(position)) {
        result.score = 0;
        result.nodes = context.nodes;
        return;
    }
    if (context.limit_reached()) {
        result.nodes = context.nodes;
        return;
    }
    PrincipalVariation best_pv{};
    int best_pv_length = 0;
    Score best_score = evaluate_fast(position, context);
    std::optional<chess::Move> root_tt_move;
    if (context.transposition_table != nullptr && tt_reuse_allowed(position)) {
        if (const auto entry =
                context.transposition_table->probe(position.key())) {
            root_tt_move = entry->best_move;
        }
    }
    std::optional<chess::Move> root_order_move = root_tt_move;
    for (int depth = 1; depth <= maximum_depth(limits); ++depth) {
        if (context.stopped) {
            break;
        }
        if (helper_skips_depth(helper_index, depth)) {
            continue;
        }
        chess::Move iteration_best_move = result.best_move;
        Score iteration_score = best_score;
        PrincipalVariation iteration_pv{};
        int iteration_pv_length = 0;
        Score alpha = -kInfinity;
        Score beta = kInfinity;
        if (depth > 1 && best_score > -eval::kMateScore + kMaxPly &&
            best_score < eval::kMateScore - kMaxPly) {
            alpha = std::max(-kInfinity, best_score - kAspirationWindow);
            beta = std::min(kInfinity, best_score + kAspirationWindow);
        }
        Score delta = kAspirationWindow;
        bool partial_accepted = false;
        const chess::Move previous_best = result.best_move;
        for (;;) {
            bool partial_improved = false;
            if (!search_root(position, root_moves, depth, alpha, beta, context,
                             iteration_best_move, iteration_score,
                             iteration_pv, iteration_pv_length,
                             root_order_move, partial_improved)) {
                // A stopped iteration is usable only when a later-ordered move
                // beat the previous best with an in-window (or fail-high) score.
                partial_accepted = partial_improved && context.stopped &&
                                   iteration_score > alpha;
                break;
            }
            const bool fail_low = iteration_score <= alpha && alpha != -kInfinity;
            const bool fail_high = iteration_score >= beta && beta != kInfinity;
            if (fail_low || fail_high) {
                ++context.aspiration_researches;
                if (delta > 1000 ||
                    iteration_score <= -eval::kMateScore + kMaxPly ||
                    iteration_score >= eval::kMateScore - kMaxPly) {
                    alpha = -kInfinity;
                    beta = kInfinity;
                } else if (fail_low) {
                    alpha = std::max(-kInfinity, iteration_score - delta);
                } else {
                    beta = std::min(kInfinity, iteration_score + delta);
                }
                delta *= 2;
                continue;
            }
            break;
        }
        if (context.stopped) {
            if (partial_accepted && !same_move(iteration_best_move, previous_best)) {
                result.best_move = iteration_best_move;
                best_score = iteration_score;
                best_pv = iteration_pv;
                best_pv_length = iteration_pv_length;
            }
            break;
        }
        if (context.transposition_table != nullptr &&
            iteration_pv_length < depth) {
            PrincipalVariation tt_pv{};
            int tt_pv_length = 0;
            reconstruct_tt_pv(position, iteration_best_move, depth,
                              context.transposition_table, tt_pv,
                              tt_pv_length);
            if (tt_pv_length > iteration_pv_length) {
                iteration_pv = tt_pv;
                iteration_pv_length = tt_pv_length;
            }
        }
        const bool best_changed =
            depth > 1 && !same_move(result.best_move, iteration_best_move);
        stable_iterations = best_changed ? 0 : stable_iterations + 1;
        result.best_move = iteration_best_move;
        // Only accepted iterations replace the hint used by all root retries.
        root_order_move = iteration_best_move;
        best_score = iteration_score;
        best_pv = iteration_pv;
        best_pv_length = iteration_pv_length;
        result.depth = depth;
        if (context.transposition_table != nullptr &&
            tt_reuse_allowed(position)) {
            context.transposition_table->store(
                TTEntry{position.key(), iteration_best_move,
                        score_to_tt(iteration_score, 0),
                        static_cast<std::int16_t>(depth), Bound::Exact, 0});
        }
        if (limits.soft_time && depth >= 4) {
            double factor = 1.0;
            if (best_changed) {
                factor = 1.4;
            } else if (stable_iterations >= 3) {
                factor = 0.75;
            }
            const auto elapsed = std::chrono::steady_clock::now() - search_start;
            const auto budget = std::chrono::duration<double, std::milli>(
                static_cast<double>(limits.soft_time->count()) * factor * 0.6);
            if (elapsed >= budget) {
                break;
            }
        }
    }

    result.score = best_score;
    result.nodes = context.nodes;
    result.pvs_researches = context.pvs_researches;
    result.aspiration_researches = context.aspiration_researches;
    result.null_move_cutoffs = context.null_move_cutoffs;
    result.lmr_reductions = context.lmr_reductions;
    result.futility_prunes = context.futility_prunes;
    result.razor_prunes = context.razor_prunes;
    result.quiescence_nodes = context.quiescence_nodes;
    result.quiescence_in_check_nodes = context.quiescence_in_check_nodes;
    result.max_quiescence_ply = context.max_quiescence_ply;
    result.max_ply = context.max_ply;
    if (result.principal_variation.capacity() <
        static_cast<std::size_t>(best_pv_length)) {
        result.principal_variation.reserve(
            static_cast<std::size_t>(best_pv_length));
    }
    for (int index = 0; index < best_pv_length; ++index) {
        result.principal_variation.push_back(
            best_pv[static_cast<std::size_t>(index)]);
    }
}

}  // namespace

namespace {

// Creates the search accumulator for the evaluator's network, once per
// network revision; never inside a search.
void prepare_search_accumulator(const eval::Evaluator* evaluator,
                                std::optional<nnue::Accumulator>& accumulator,
                                std::uint64_t& accumulator_revision) noexcept {
    static_assert(static_cast<std::size_t>(kMaxPly) <=
                  nnue::kDefaultSnapshotCapacity);
    if (evaluator == nullptr || !evaluator->uses_nnue()) {
        accumulator.reset();
        accumulator_revision = 0;
        return;
    }
    const auto revision = evaluator->network_revision();
    if (accumulator && accumulator_revision == revision) {
        return;
    }
    // Runs at setup, or at the first search after the network changed.
    try {
        accumulator.emplace(evaluator->make_accumulator());
        accumulator->reserve_snapshots(nnue::kDefaultSnapshotCapacity);
        accumulator_revision = revision;
    } catch (...) {
        // Without an accumulator the search evaluates by full refresh.
        accumulator.reset();
        accumulator_revision = 0;
    }
}

}  // namespace

// Everything a Lazy SMP helper needs, allocated once per thread-count change.
struct SearchStorage::HelperThread {
    chess::Position position;
    SearchResult result;
    SearchLimits limits;
    std::optional<nnue::Accumulator> accumulator;
    std::uint64_t accumulator_revision = 0;
    // PV tables, state stacks and move ordering; rebuilt in place per search.
    std::optional<SearchContext> context;
    // Quiet-move history; persists across searches like the main thread's.
    ButterflyHistory history{};

    HelperThread() {
        position.reserve_history(static_cast<std::size_t>(kMaxPly));
        result.principal_variation.reserve(static_cast<std::size_t>(kMaxPly));
    }
};

SearchStorage::SearchStorage()
    : history_(std::make_unique<ButterflyHistory>()) {
    position_.reserve_history(static_cast<std::size_t>(kMaxPly));
    result_.principal_variation.reserve(static_cast<std::size_t>(kMaxPly));
    transposition_table_.resize_megabytes(16);
}

SearchStorage::~SearchStorage() = default;

void SearchStorage::set_position(const chess::Position& position) {
    position_.reserve_history(position.history().size() +
                              static_cast<std::size_t>(kMaxPly));
    position_ = position;
}

SearchStorage::EvaluatorState SearchStorage::evaluator_state(
    const eval::Evaluator* evaluator) noexcept {
    if (evaluator == nullptr) {
        return {};
    }
    return {evaluator->generation(), evaluator->network_revision(),
            evaluator->nnue_failed()};
}

void SearchStorage::set_evaluator(const eval::Evaluator* evaluator) noexcept {
    const auto state = evaluator_state(evaluator);
    if (evaluator_ != evaluator || evaluator_state_ != state) {
        clear_search_state();
    }
    evaluator_ = evaluator;
    evaluator_state_ = state;
    prepare_accumulator();
}

void SearchStorage::prepare_accumulator() noexcept {
    prepare_search_accumulator(evaluator_, accumulator_,
                               accumulator_revision_);
    for (auto& helper : helpers_) {
        prepare_search_accumulator(evaluator_, helper->accumulator,
                                   helper->accumulator_revision);
    }
}

void SearchStorage::set_thread_count(std::size_t threads) {
    threads = std::clamp<std::size_t>(threads, 1U, kMaxSearchThreads);
    const auto helper_count = threads - 1U;
    if (helper_count <= helpers_.size()) {
        helpers_.resize(helper_count);
        return;
    }
    std::vector<std::unique_ptr<HelperThread>> added;
    added.reserve(helper_count - helpers_.size());
    while (helpers_.size() + added.size() < helper_count) {
        auto helper = std::make_unique<HelperThread>();
        prepare_search_accumulator(evaluator_, helper->accumulator,
                                   helper->accumulator_revision);
        added.push_back(std::move(helper));
    }
    helpers_.reserve(helper_count);
    for (auto& helper : added) {
        helpers_.push_back(std::move(helper));
    }
}

void SearchStorage::resize_transposition_table(std::size_t megabytes) {
    transposition_table_.resize_megabytes(megabytes);
}

void SearchStorage::clear_transposition_table() {
    transposition_table_.clear();
}

void SearchStorage::clear_history() noexcept {
    history_->clear();
    for (auto& helper : helpers_) {
        helper->history.clear();
    }
}

void SearchStorage::age_history() noexcept {
    if constexpr (kHistoryAging) {
        history_->age();
        for (auto& helper : helpers_) {
            helper->history.age();
        }
    }
}

void SearchStorage::clear_search_state() noexcept {
    transposition_table_.clear();
    clear_history();
}

const ButterflyHistory& SearchStorage::history() const noexcept {
    return *history_;
}

std::size_t SearchStorage::transposition_table_capacity() const noexcept {
    return transposition_table_.capacity();
}

const SearchResult& SearchStorage::result() const noexcept {
    return result_;
}

void SearchStorage::prepare_parallel_search() {
    // The same preparation search() does on its worker, done here before any
    // thread starts: the table is shared and may only change while idle.
    const auto state = evaluator_state(evaluator_);
    if (evaluator_state_ != state) {
        clear_search_state();
        evaluator_state_ = state;
    }
    transposition_table_.new_search();
    prepare_accumulator();
    age_history();
    shared_nodes_.store(0U, std::memory_order_relaxed);
    for (auto& helper : helpers_) {
        helper->position.reserve_history(position_.history().size() +
                                         static_cast<std::size_t>(kMaxPly));
        helper->position = position_;
    }
}

void SearchStorage::run_parallel_main(const SearchLimits& limits) {
    nnue::Accumulator* accumulator =
        nnue_rebuild_reference_ || !accumulator_ ? nullptr : &*accumulator_;
    run_search(position_, limits, result_, &transposition_table_, evaluator_,
               accumulator, ThreadSetup{&shared_nodes_, 0U, history_.get()});
}

void SearchStorage::run_helper(std::size_t index,
                               const std::atomic<bool>* stop) {
    auto& helper = *helpers_[index];
    // Helpers search until stopped: no depth, node, or time limit of their
    // own, and they never report.
    helper.limits = SearchLimits{};
    helper.limits.infinite = true;
    helper.limits.stop = stop;
    nnue::Accumulator* accumulator =
        nnue_rebuild_reference_ || !helper.accumulator
            ? nullptr
            : &*helper.accumulator;
    run_search(helper.position, helper.limits, helper.result,
               &transposition_table_, evaluator_, accumulator,
               ThreadSetup{&shared_nodes_, index + 1U, &helper.history},
               &helper.context);
}

void SearchStorage::finish_parallel_search() {
    // Every thread flushed its count when its search returned.
    result_.nodes = shared_nodes_.load(std::memory_order_relaxed);
    // An NNUE session that failed during the search left NNUE-contract
    // entries in the shared table (no thread could clear it while others
    // used it); every thread is joined now.
    const auto state = evaluator_state(evaluator_);
    if (evaluator_state_ != state) {
        clear_search_state();
        evaluator_state_ = state;
    }
}

SearchResult search(chess::Position position, const SearchLimits& limits) {
    SearchResult result;
    run_search(position, limits, result, nullptr, nullptr, nullptr);
    return result;
}

void search(SearchStorage& storage, const SearchLimits& limits) {
    const auto state = SearchStorage::evaluator_state(storage.evaluator_);
    if (storage.evaluator_state_ != state) {
        storage.clear_search_state();
        storage.evaluator_state_ = state;
    }
    storage.transposition_table_.new_search();
    storage.prepare_accumulator();
    nnue::Accumulator* accumulator =
        storage.nnue_rebuild_reference_ || !storage.accumulator_
            ? nullptr
            : &*storage.accumulator_;
    storage.age_history();
    run_search(storage.position_, limits, storage.result_,
               &storage.transposition_table_, storage.evaluator_,
               accumulator, ThreadSetup{nullptr, 0U, storage.history_.get()});
    // A session that failed during this search is recorded so the next
    // search does not clear again; its NNUE-era entries were already dropped.
    // History learned under the failed contract is dropped too, so the next
    // search matches a fresh one (as in finish_parallel_search).
    const auto after = SearchStorage::evaluator_state(storage.evaluator_);
    if (after != storage.evaluator_state_) {
        storage.clear_history();
    }
    storage.evaluator_state_ = after;
}

SearchController::SearchController(
    std::function<void(const SearchResult&)> completion)
    : completion_(std::move(completion)) {}

SearchController::~SearchController() {
    request_stop();
    wait();
}

void SearchController::start(chess::Position position, SearchLimits limits) {
    request_stop();
    wait();
    storage_.set_position(position);
    stop_.store(false, std::memory_order_relaxed);
    helpers_stop_.store(false, std::memory_order_relaxed);
    limits.stop = &stop_;
    const bool parallel = storage_.thread_count() > 1U;
    if (parallel) {
        storage_.prepare_parallel_search();
    }
    searching_.store(true);
    try {
        if (parallel) {
            for (std::size_t index = 0; index < helpers_.size(); ++index) {
                helpers_[index] = std::jthread([this, index] {
                    storage_.run_helper(index, &helpers_stop_);
                });
            }
        }
        worker_ = std::jthread([this, limits, parallel] {
            if (parallel) {
                storage_.run_parallel_main(limits);
                // The main thread alone decides when the search ends.
                helpers_stop_.store(true, std::memory_order_relaxed);
                for (auto& helper : helpers_) {
                    helper.join();
                }
                storage_.finish_parallel_search();
            } else {
                search(storage_, limits);
            }
            if (limits.infinite && !limits.depth && !limits.nodes &&
                !limits.move_time) {
                // Internal completion (draw, terminal root, or depth ceiling)
                // does not end an unbounded UCI infinite search.
                stop_.wait(false, std::memory_order_relaxed);
            }
            if (completion_) {
                completion_(storage_.result());
            }
            searching_.store(false);
        });
    } catch (...) {
        helpers_stop_.store(true, std::memory_order_relaxed);
        for (auto& helper : helpers_) {
            if (helper.joinable()) {
                helper.join();
            }
        }
        searching_.store(false);
        throw;
    }
}

void SearchController::set_evaluator(const eval::Evaluator* evaluator) {
    request_stop();
    wait();
    evaluator_ = evaluator;
    storage_.set_evaluator(evaluator);
}

void SearchController::set_hash_size(std::size_t megabytes) {
    request_stop();
    wait();
    storage_.resize_transposition_table(megabytes);
}

void SearchController::new_game() {
    request_stop();
    wait();
    storage_.clear_transposition_table();
    storage_.clear_history();
}

void SearchController::set_threads(std::size_t threads) {
    request_stop();
    wait();
    threads = std::clamp<std::size_t>(threads, 1U, kMaxSearchThreads);
    std::vector<std::jthread> helpers(threads - 1U);
    storage_.set_thread_count(threads);
    helpers_ = std::move(helpers);
}

void SearchController::request_stop() {
    helpers_stop_.store(true, std::memory_order_relaxed);
    stop_.store(true, std::memory_order_relaxed);
    stop_.notify_all();
}

void SearchController::wait() {
    if (worker_.joinable()) {
        worker_.join();
    }
}

bool SearchController::searching() const {
    return searching_.load();
}

}  // namespace search
