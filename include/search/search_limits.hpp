#pragma once

#include <chrono>
#include <cstdint>
#include <optional>

namespace search {

struct SearchLimits {
    std::optional<int> depth;
    std::optional<std::uint64_t> nodes;
    std::optional<std::chrono::milliseconds> move_time;
    // The synchronous API searches to its maximum supported depth; callers
    // that need cancellation should use a bounded node or time limit.
    bool infinite = false;
};

}  // namespace search
