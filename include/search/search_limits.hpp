#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <optional>

namespace search {

struct SearchLimits {
    std::optional<int> depth;
    std::optional<std::uint64_t> nodes;
    std::optional<std::chrono::milliseconds> move_time;
    bool infinite = false;
    // Caller keeps this alive until search returns. Null means no cancellation.
    const std::atomic<bool>* stop = nullptr;
};

}  // namespace search
