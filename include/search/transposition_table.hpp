#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "chess/move.hpp"
#include "eval/evaluator.hpp"

namespace search {

using Score = eval::Score;

enum class Bound : std::uint8_t { Exact, Lower, Upper };

struct TTEntry {
    std::uint64_t key = 0;
    chess::Move best_move{};
    Score score = 0;
    std::int16_t depth = 0;
    Bound bound = Bound::Exact;
    std::uint8_t generation = 0;
};

constexpr Score score_to_tt(Score score, int ply) noexcept {
    constexpr Score mate_threshold = eval::kMateScore - 1000;
    if (score >= mate_threshold) {
        return score + ply;
    }
    if (score <= -mate_threshold) {
        return score - ply;
    }
    return score;
}

constexpr Score score_from_tt(Score score, int ply) noexcept {
    constexpr Score mate_threshold = eval::kMateScore - 1000;
    if (score >= mate_threshold) {
        return score - ply;
    }
    if (score <= -mate_threshold) {
        return score + ply;
    }
    return score;
}

class TranspositionTable {
public:
    void resize_megabytes(std::size_t megabytes);
    void clear();
    void new_search();
    const TTEntry* probe(std::uint64_t key) const noexcept;
    void store(const TTEntry& entry);
    std::size_t capacity() const noexcept;

private:
    static constexpr std::size_t kBucketSize = 4;
    using Bucket = std::array<TTEntry, kBucketSize>;

    std::vector<Bucket> buckets_;
    std::size_t bucket_mask_ = 0;
    std::uint8_t generation_ = 1;
};

}  // namespace search
