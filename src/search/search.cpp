#include "search/search.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>

#include "chess/movegen.hpp"

namespace search {

namespace {

constexpr Score kInfinity = eval::kMateScore + 1000;
constexpr int kMaxSearchDepth = 64;
constexpr int kMaxPly = 128;
// ponytail: bound quiescence extensions at eight plies; replace with
// repetition-aware extensions if baseline strength needs more horizon.
constexpr int kMaxQuiescencePly = 8;
constexpr std::array<Score, 7> move_values{{
    0, 100, 320, 330, 500, 900, 0,
}};

using PrincipalVariation = std::array<chess::Move, kMaxPly>;

struct SearchContext {
    const SearchLimits& limits;
    std::uint64_t nodes = 0;
    bool stopped = false;
    std::optional<std::chrono::steady_clock::time_point> deadline;

    explicit SearchContext(const SearchLimits& search_limits)
        : limits(search_limits) {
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
        if (limits.nodes && nodes >= *limits.nodes) {
            stopped = true;
            return true;
        }
        if (deadline && std::chrono::steady_clock::now() >= *deadline) {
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
        return true;
    }
};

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

Score move_order_score(const chess::Position& position,
                       const chess::Move& move) {
    Score score = 0;
    if (move.flag == chess::MoveFlag::Capture ||
        move.flag == chess::MoveFlag::EnPassant) {
        auto captured = position.piece_at(move.to);
        if (move.flag == chess::MoveFlag::EnPassant) {
            captured = chess::make_piece(chess::opposite(position.side_to_move()),
                                         chess::PieceType::Pawn);
        }
        score += 10000 +
                 move_values[static_cast<std::size_t>(
                     chess::piece_type(captured))];
    }
    if (move.flag == chess::MoveFlag::Promotion) {
        score += 8000 +
                 move_values[static_cast<std::size_t>(move.promotion)];
    }
    return score;
}

void order_moves(const chess::Position& position, chess::MoveList& moves) {
    for (std::uint16_t index = 1; index < moves.size; ++index) {
        const auto current = moves.moves[index];
        const auto current_score = move_order_score(position, current);
        auto insertion = index;
        while (insertion > 0) {
            const auto previous = moves.moves[insertion - 1];
            if (move_order_score(position, previous) >= current_score) {
                break;
            }
            moves.moves[insertion] = previous;
            --insertion;
        }
        moves.moves[insertion] = current;
    }
}

Score quiescence(chess::Position& position, Score alpha, Score beta, int ply,
                 int quiescence_ply, SearchContext& context,
                 PrincipalVariation& pv,
                 int& pv_length);

Score negamax(chess::Position& position, int depth, Score alpha, Score beta,
              int ply, SearchContext& context, PrincipalVariation& pv,
              int& pv_length) {
    pv_length = 0;
    if (depth <= 0 || ply >= kMaxPly - 1) {
        return quiescence(position, alpha, beta, ply, 0, context, pv,
                          pv_length);
    }
    if (!context.enter_node()) {
        return 0;
    }

    auto moves = chess::generate_legal_moves(position);
    if (moves.size == 0) {
        return terminal_score(position, moves, ply);
    }
    if (chess::is_threefold_repetition(position)) {
        return 0;
    }
    order_moves(position, moves);

    Score best_score = -kInfinity;
    bool found_move = false;
    for (std::uint16_t index = 0; index < moves.size; ++index) {
        chess::StateInfo state;
        chess::make_move(position, moves.moves[index], state);
        PrincipalVariation child_pv{};
        int child_length = 0;
        const auto score = -negamax(position, depth - 1, -beta, -alpha,
                                    ply + 1, context, child_pv,
                                    child_length);
        chess::unmake_move(position, moves.moves[index], state);

        if (context.stopped) {
            return 0;
        }
        if (!found_move || score > best_score) {
            best_score = score;
            found_move = true;
        }
        if (score > alpha) {
            alpha = score;
            pv[0] = moves.moves[index];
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
    return found_move ? best_score : 0;
}

Score quiescence(chess::Position& position, Score alpha, Score beta, int ply,
                 int quiescence_ply, SearchContext& context,
                 PrincipalVariation& pv,
                 int& pv_length) {
    pv_length = 0;
    if (!context.enter_node()) {
        return 0;
    }

    const auto side = position.side_to_move();
    auto moves = chess::generate_legal_moves(position);
    if (moves.size == 0) {
        return terminal_score(position, moves, ply);
    }
    if (chess::is_threefold_repetition(position)) {
        return 0;
    }

    const bool in_check = position.in_check(side);
    if (ply >= kMaxPly - 1) {
        return eval::evaluate_classical(position);
    }
    if (quiescence_ply >= kMaxQuiescencePly && !in_check) {
        return eval::evaluate_classical(position);
    }

    Score best_score = -kInfinity;
    bool found_move = false;
    if (!in_check) {
        const auto stand_pat = eval::evaluate_classical(position);
        if (stand_pat >= beta) {
            return stand_pat;
        }
        if (stand_pat > alpha) {
            alpha = stand_pat;
        }
        best_score = stand_pat;
        found_move = true;
    }

    order_moves(position, moves);
    for (std::uint16_t index = 0; index < moves.size; ++index) {
        const auto move = moves.moves[index];
        chess::StateInfo state;
        chess::make_move(position, move, state);
        const auto gives_check = position.in_check(chess::opposite(side));
        if (!in_check && move.flag != chess::MoveFlag::Capture &&
            move.flag != chess::MoveFlag::EnPassant &&
            move.flag != chess::MoveFlag::Promotion && !gives_check) {
            chess::unmake_move(position, move, state);
            continue;
        }

        PrincipalVariation child_pv{};
        int child_length = 0;
        const auto score =
            -quiescence(position, -beta, -alpha, ply + 1,
                        quiescence_ply + 1, context, child_pv, child_length);
        chess::unmake_move(position, move, state);
        if (context.stopped) {
            return 0;
        }
        if (!found_move || score > best_score) {
            best_score = score;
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
            break;
        }
    }
    return found_move ? best_score : alpha;
}

bool search_root(chess::Position& position, const chess::MoveList& root_moves,
                 int depth, SearchContext& context, chess::Move& best_move,
                 Score& best_score, PrincipalVariation& best_pv,
                 int& best_pv_length) {
    if (!context.enter_node()) {
        return false;
    }

    auto moves = root_moves;
    order_moves(position, moves);
    Score alpha = -kInfinity;
    Score iteration_score = -kInfinity;
    bool found_move = false;
    for (std::uint16_t index = 0; index < moves.size; ++index) {
        chess::StateInfo state;
        chess::make_move(position, moves.moves[index], state);
        PrincipalVariation child_pv{};
        int child_length = 0;
        const auto score = -negamax(position, depth - 1, -kInfinity, -alpha,
                                    1, context, child_pv, child_length);
        chess::unmake_move(position, moves.moves[index], state);
        if (context.stopped) {
            return false;
        }
        if (!found_move || score > iteration_score) {
            iteration_score = score;
            best_move = moves.moves[index];
            best_pv[0] = moves.moves[index];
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

void run_search(chess::Position& position, const SearchLimits& limits,
                SearchResult& result) {
    result.best_move = {};
    result.score = 0;
    result.depth = 0;
    result.nodes = 0;
    result.principal_variation.clear();
    SearchContext context(limits);
    position.reserve_history(
        position.history().size() + static_cast<std::size_t>(kMaxPly));
    const auto root_moves = chess::generate_legal_moves(position);
    if (root_moves.size == 0) {
        result.score = position.in_check(position.side_to_move())
                           ? -eval::kMateScore
                           : 0;
        result.nodes = context.nodes;
        return;
    }

    result.best_move = root_moves.moves[0];
    if (chess::is_threefold_repetition(position)) {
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
    Score best_score = eval::evaluate_classical(position);

    for (int depth = 1; depth <= maximum_depth(limits); ++depth) {
        if (context.stopped) {
            break;
        }
        chess::Move iteration_best_move = result.best_move;
        Score iteration_score = best_score;
        PrincipalVariation iteration_pv{};
        int iteration_pv_length = 0;
        if (!search_root(position, root_moves, depth, context,
                         iteration_best_move, iteration_score, iteration_pv,
                         iteration_pv_length)) {
            break;
        }
        result.best_move = iteration_best_move;
        best_score = iteration_score;
        best_pv = iteration_pv;
        best_pv_length = iteration_pv_length;
        result.depth = depth;
    }

    result.score = best_score;
    result.nodes = context.nodes;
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

SearchStorage::SearchStorage() {
    position_.reserve_history(static_cast<std::size_t>(kMaxPly));
    result_.principal_variation.reserve(static_cast<std::size_t>(kMaxPly));
}

void SearchStorage::set_position(const chess::Position& position) {
    position_.reserve_history(position.history().size() +
                              static_cast<std::size_t>(kMaxPly));
    position_ = position;
}

const SearchResult& SearchStorage::result() const noexcept {
    return result_;
}

SearchResult search(chess::Position position, const SearchLimits& limits) {
    SearchResult result;
    run_search(position, limits, result);
    return result;
}

void search(SearchStorage& storage, const SearchLimits& limits) {
    run_search(storage.position_, limits, storage.result_);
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
    limits.stop = &stop_;
    searching_.store(true);
    try {
        worker_ = std::jthread([this, limits] {
            search(storage_, limits);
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
        searching_.store(false);
        throw;
    }
}

void SearchController::request_stop() {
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
