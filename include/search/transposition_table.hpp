#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>

#include "chess/move.hpp"
#include "eval/evaluator.hpp"

namespace search {

using Score = eval::Score;

// None marks an entry that only caches a static eval (no searched score);
// it never produces a cutoff.
enum class Bound : std::uint8_t { Exact, Lower, Upper, None };

// Static eval value meaning "not stored" (in-check nodes, root stores).
inline constexpr Score kNoStaticEval = std::numeric_limits<std::int16_t>::min();

struct TTEntry {
    std::uint64_t key = 0;
    chess::Move best_move{};
    Score score = 0;
    std::int16_t depth = 0;
    Bound bound = Bound::Exact;
    std::uint8_t generation = 0;
    // Raw (uncorrected) static eval of the position, or kNoStaticEval.
    Score static_eval = kNoStaticEval;
    // The node was on (or was once on) the principal variation.
    bool tt_pv = false;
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

// A slot is two 64-bit words, so a bucket of four stays 64 bytes.
//
// data:
//   bits  0-5   move from      bits  6-11  move to
//   bits 12-14  promotion      bits 15-17  move flag
//   bits 18-33  score (int16)  bits 34-41  depth (uint8, clamped 0..255)
//   bits 42-43  bound          bits 44-51  generation
//   bit  52     ttPv
// check = ((key & kTTKeyMask) | static_eval as uint16) ^ mix(data), where
// mix(data) is data times an odd 64-bit constant.
//
// The static eval needs 16 bits that data does not have, so it takes the
// low 16 bits of the stored key. The bucket index already fixes the low
// log2(bucket count) key bits (16 or more from 4 MB up; the default table is
// 16 MB), and the 48 high bits are still compared, so a false hit needs a
// 48-bit match within one bucket. Mixing data by multiplication (instead of
// a plain XOR) makes the compared key bits depend on every data bit: a torn
// slot (data and check from different writes) fails the key test unless the
// two data words collide in the 48 compared bits, so a torn read cannot pair
// one write's move/score with another write's eval. Scores outside int16
// and depths outside 0..255 are clamped; evals are clamped to
// [-32767, 32767] (-32768 encodes kNoStaticEval).
inline constexpr std::uint64_t kTTKeyMask = ~std::uint64_t{0xFFFF};

struct PackedTTEntry {
    std::uint64_t data = 0;
    std::uint64_t check = 0;
};

PackedTTEntry pack_tt_entry(const TTEntry& entry) noexcept;
// The entry stored in (data, check) if its key matches `key`.
std::optional<TTEntry> unpack_tt_entry(std::uint64_t key, std::uint64_t data,
                                       std::uint64_t check) noexcept;

// Lock-free table shared between search threads. Each slot is two relaxed
// atomics (data, check); a torn write fails the key check and reads as a
// miss. resize_megabytes, clear, and new_search are NOT thread safe: call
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
        std::atomic<std::uint64_t> check{0};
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
