#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>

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

// Packed layout of the 64-bit data word (the key is stored as key ^ data):
//   bits  0-5   move from      bits  6-11  move to
//   bits 12-14  promotion      bits 15-17  move flag
//   bits 18-33  score (int16)  bits 34-41  depth (uint8, clamped 0..255)
//   bits 42-43  bound          bits 44-51  generation
// Scores outside int16 and depths outside 0..255 are clamped when packed.
std::uint64_t pack_tt_data(const TTEntry& entry) noexcept;
TTEntry unpack_tt_entry(std::uint64_t key, std::uint64_t data) noexcept;

// Lock-free table shared between search threads. Each slot is two relaxed
// atomics (data, key ^ data); a torn write fails the key check and reads as
// a miss. resize_megabytes, clear, and new_search are NOT thread safe: call
// them only while no search is running.
class TranspositionTable {
public:
    void resize_megabytes(std::size_t megabytes);
    void clear();
    void new_search();
    std::optional<TTEntry> probe(std::uint64_t key) const noexcept;
    void store(const TTEntry& entry);
    std::size_t capacity() const noexcept;

private:
    static constexpr std::size_t kBucketSize = 4;
    struct Slot {
        std::atomic<std::uint64_t> data{0};
        std::atomic<std::uint64_t> key_xor_data{0};
    };
    struct alignas(64) Bucket {
        std::array<Slot, kBucketSize> slots;
    };
    static_assert(sizeof(Bucket) == 64);

    std::unique_ptr<Bucket[]> buckets_;
    std::size_t bucket_count_ = 0;
    std::size_t bucket_mask_ = 0;
    std::uint8_t generation_ = 1;
};

}  // namespace search
