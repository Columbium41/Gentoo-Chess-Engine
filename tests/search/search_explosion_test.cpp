// Node-budget regression for the heavy-queen quiescence explosion
// (plans/2026-10-09-queen-ending-search-explosion.md). Before the fix these
// depth-4 searches took ~1.89M and ~190k nodes; the budgets are 2x the
// accepted engine's counts, so a regression back to quiet checks at every
// quiescence ply fails loudly while normal tuning noise does not.
#include <cassert>
#include <cstdint>
#include <iostream>
#include <string>
#include <variant>

#include "chess/fen.hpp"
#include "search/search.hpp"

namespace {

std::string uci_move(const chess::Move& move) {
    std::string result;
    result += static_cast<char>('a' + chess::file_of(move.from));
    result += static_cast<char>('1' + chess::rank_of(move.from));
    result += static_cast<char>('a' + chess::file_of(move.to));
    result += static_cast<char>('1' + chess::rank_of(move.to));
    return result;
}

search::SearchResult search_depth(const char* fen, int depth) {
    const auto parsed = chess::parse_fen(fen);
    assert(std::holds_alternative<chess::Position>(parsed));
    // Classical evaluator and the engine's default 16 MB table, as UCI uses.
    search::SearchStorage storage;
    storage.set_position(std::get<chess::Position>(parsed));
    search::SearchLimits limits;
    limits.depth = depth;
    search::search(storage, limits);
    const auto& result = storage.result();
    std::cerr << fen << ": depth " << result.depth << " nodes "
              << result.nodes << " qnodes " << result.quiescence_nodes
              << " seldepth " << result.max_ply << " bestmove "
              << uci_move(result.best_move) << " score " << result.score
              << '\n';
    return result;
}

}  // namespace

int main() {
    constexpr auto kMateThreshold = eval::kMateScore - 1000;
    // 2x the accepted engine's classical depth-4 node counts (267 and 1,621).
    constexpr std::uint64_t kTwoQueensNodeBudget = 534;
    constexpr std::uint64_t kHangingRookNodeBudget = 3'242;

    const auto two_queens =
        search_depth("8/8/8/8/8/5q2/2k4K/1q6 b - - 0 1", 4);
    assert(two_queens.depth == 4);
    assert(uci_move(two_queens.best_move) == "b1h1");
    assert(two_queens.score >= kMateThreshold);
    assert(two_queens.nodes < kTwoQueensNodeBudget);

    const auto hanging_rook =
        search_depth("3r2k1/8/8/8/8/8/8/3Q2K1 w - - 0 1", 4);
    assert(hanging_rook.depth == 4);
    assert(uci_move(hanging_rook.best_move) == "d1d8");
    assert(hanging_rook.nodes < kHangingRookNodeBudget);
    return 0;
}
