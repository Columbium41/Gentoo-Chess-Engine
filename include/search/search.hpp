#pragma once

#include <cstdint>
#include <vector>

#include "chess/move.hpp"
#include "chess/position.hpp"
#include "eval/evaluator.hpp"
#include "search/search_limits.hpp"

namespace search {

using Score = eval::Score;

struct SearchResult {
    chess::Move best_move{};
    Score score = 0;
    int depth = 0;
    std::uint64_t nodes = 0;
    std::vector<chess::Move> principal_variation;
};

SearchResult search(chess::Position position, const SearchLimits& limits);

}  // namespace search
