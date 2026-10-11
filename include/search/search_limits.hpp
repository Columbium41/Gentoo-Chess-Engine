#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <optional>

namespace search {

struct SearchLimits {
    std::optional<int> depth;
    std::optional<std::uint64_t> nodes;
    // Hard deadline: the search stops immediately when it is reached.
    std::optional<std::chrono::milliseconds> move_time;
    // Soft target set from clocks: iterative deepening stops between
    // iterations once it is (adaptively) exceeded. Never exceeds move_time.
    std::optional<std::chrono::milliseconds> soft_time;
    bool infinite = false;
    // Caller keeps this alive until search returns. Null means no cancellation.
    const std::atomic<bool>* stop = nullptr;
};

}  // namespace search
