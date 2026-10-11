#include "search/transposition_table.hpp"

#include <algorithm>
#include <bit>
#include <limits>

namespace search {

void TranspositionTable::resize_megabytes(std::size_t megabytes) {
    constexpr std::size_t bytes_per_megabyte = 1024U * 1024U;
    if (megabytes == 0U) {
        buckets_.clear();
        bucket_mask_ = 0;
        generation_ = 1;
        return;
    }

    const auto max_size = std::numeric_limits<std::size_t>::max();
    const auto bytes = megabytes > max_size / bytes_per_megabyte
                           ? max_size
                           : megabytes * bytes_per_megabyte;
    const auto available_buckets = std::max<std::size_t>(1U,
                                                         bytes / sizeof(Bucket));
    const auto bucket_count = std::bit_floor(available_buckets);
    buckets_.assign(bucket_count, Bucket{});
    bucket_mask_ = bucket_count - 1U;
    generation_ = 1;
}

void TranspositionTable::clear() {
    for (auto& bucket : buckets_) {
        for (auto& entry : bucket) {
            entry = TTEntry{};
        }
    }
    ++generation_;
    if (generation_ == 0U) {
        generation_ = 1;
    }
}

void TranspositionTable::new_search() {
    ++generation_;
    if (generation_ != 0U) {
        return;
    }
    for (auto& bucket : buckets_) {
        for (auto& entry : bucket) {
            entry = TTEntry{};
        }
    }
    generation_ = 1;
}

const TTEntry* TranspositionTable::probe(std::uint64_t key) const noexcept {
    if (buckets_.empty()) {
        return nullptr;
    }
    const auto& bucket = buckets_[static_cast<std::size_t>(key) & bucket_mask_];
    for (const auto& entry : bucket) {
        if (entry.generation != 0U && entry.key == key) {
            return &entry;
        }
    }
    return nullptr;
}

void TranspositionTable::store(const TTEntry& entry) {
    if (buckets_.empty()) {
        return;
    }

    auto candidate = entry;
    candidate.generation = generation_;
    auto& bucket = buckets_[static_cast<std::size_t>(entry.key) & bucket_mask_];

    // A key appears at most once per bucket: update an existing entry in
    // place before considering any replacement slot.
    for (auto& current : bucket) {
        if (current.generation != 0U && current.key == candidate.key) {
            if (candidate.depth > current.depth ||
                (candidate.depth == current.depth &&
                 candidate.bound == Bound::Exact)) {
                if (candidate.best_move.from == candidate.best_move.to) {
                    // No real best move (e.g. a fail-low node); keep the
                    // previously known one for move ordering.
                    candidate.best_move = current.best_move;
                }
                current = candidate;
            }
            return;
        }
    }

    TTEntry* replacement = nullptr;
    for (auto& current : bucket) {
        if (current.generation != generation_) {
            current = candidate;
            return;
        }
        if (replacement == nullptr || current.depth < replacement->depth ||
            (current.depth == replacement->depth &&
             current.bound != Bound::Exact &&
             replacement->bound == Bound::Exact)) {
            replacement = &current;
        }
    }
    if (replacement != nullptr) {
        *replacement = candidate;
    }
}

std::size_t TranspositionTable::capacity() const noexcept {
    return buckets_.size() * kBucketSize;
}

}  // namespace search
