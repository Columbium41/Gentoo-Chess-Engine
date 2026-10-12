#include "search/transposition_table.hpp"

#include <algorithm>
#include <bit>
#include <limits>

namespace search {

namespace {
constexpr auto kRelaxed = std::memory_order_relaxed;
}  // namespace

std::uint64_t pack_tt_data(const TTEntry& entry) noexcept {
    const auto score = static_cast<std::uint16_t>(static_cast<std::int16_t>(
        std::clamp<Score>(entry.score, std::numeric_limits<std::int16_t>::min(),
                          std::numeric_limits<std::int16_t>::max())));
    const auto depth = static_cast<std::uint64_t>(
        std::clamp<int>(entry.depth, 0, 255));
    return static_cast<std::uint64_t>(entry.best_move.from) |
           static_cast<std::uint64_t>(entry.best_move.to) << 6U |
           static_cast<std::uint64_t>(entry.best_move.promotion) << 12U |
           static_cast<std::uint64_t>(entry.best_move.flag) << 15U |
           static_cast<std::uint64_t>(score) << 18U | depth << 34U |
           static_cast<std::uint64_t>(entry.bound) << 42U |
           static_cast<std::uint64_t>(entry.generation) << 44U;
}

TTEntry unpack_tt_entry(std::uint64_t key, std::uint64_t data) noexcept {
    TTEntry entry;
    entry.key = key;
    entry.best_move.from = static_cast<chess::Square>(data & 0x3FU);
    entry.best_move.to = static_cast<chess::Square>(data >> 6U & 0x3FU);
    entry.best_move.promotion =
        static_cast<chess::PieceType>(data >> 12U & 0x7U);
    entry.best_move.flag = static_cast<chess::MoveFlag>(data >> 15U & 0x7U);
    entry.score = static_cast<std::int16_t>(
        static_cast<std::uint16_t>(data >> 18U & 0xFFFFU));
    entry.depth = static_cast<std::int16_t>(data >> 34U & 0xFFU);
    entry.bound = static_cast<Bound>(data >> 42U & 0x3U);
    entry.generation = static_cast<std::uint8_t>(data >> 44U & 0xFFU);
    return entry;
}

namespace {
constexpr std::uint8_t generation_of(std::uint64_t data) noexcept {
    return static_cast<std::uint8_t>(data >> 44U & 0xFFU);
}
}  // namespace

void TranspositionTable::resize_megabytes(std::size_t megabytes) {
    constexpr std::size_t bytes_per_megabyte = 1024U * 1024U;
    generation_ = 1;
    if (megabytes == 0U) {
        buckets_.reset();
        bucket_count_ = 0;
        bucket_mask_ = 0;
        return;
    }

    const auto max_size = std::numeric_limits<std::size_t>::max();
    const auto bytes = megabytes > max_size / bytes_per_megabyte
                           ? max_size
                           : megabytes * bytes_per_megabyte;
    const auto available_buckets = std::max<std::size_t>(1U,
                                                         bytes / sizeof(Bucket));
    bucket_count_ = std::bit_floor(available_buckets);
    buckets_.reset();
    buckets_ = std::make_unique<Bucket[]>(bucket_count_);
    bucket_mask_ = bucket_count_ - 1U;
}

void TranspositionTable::clear() {
    for (std::size_t index = 0; index < bucket_count_; ++index) {
        for (auto& slot : buckets_[index].slots) {
            slot.data.store(0, kRelaxed);
            slot.key_xor_data.store(0, kRelaxed);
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
    for (std::size_t index = 0; index < bucket_count_; ++index) {
        for (auto& slot : buckets_[index].slots) {
            slot.data.store(0, kRelaxed);
            slot.key_xor_data.store(0, kRelaxed);
        }
    }
    generation_ = 1;
}

std::optional<TTEntry> TranspositionTable::probe(
    std::uint64_t key) const noexcept {
    if (bucket_count_ == 0U) {
        return std::nullopt;
    }
    const auto& bucket = buckets_[static_cast<std::size_t>(key) & bucket_mask_];
    for (const auto& slot : bucket.slots) {
        const auto data = slot.data.load(kRelaxed);
        if (generation_of(data) != 0U &&
            (slot.key_xor_data.load(kRelaxed) ^ data) == key) {
            return unpack_tt_entry(key, data);
        }
    }
    return std::nullopt;
}

void TranspositionTable::store(const TTEntry& entry) {
    if (bucket_count_ == 0U) {
        return;
    }

    auto candidate = entry;
    candidate.generation = generation_;
    auto& bucket = buckets_[static_cast<std::size_t>(entry.key) & bucket_mask_];

    const auto write = [&](Slot& slot, const TTEntry& value) {
        const auto data = pack_tt_data(value);
        slot.data.store(data, kRelaxed);
        slot.key_xor_data.store(value.key ^ data, kRelaxed);
    };

    // A key appears at most once per bucket: update an existing entry in
    // place before considering any replacement slot.
    for (auto& slot : bucket.slots) {
        const auto data = slot.data.load(kRelaxed);
        if (generation_of(data) != 0U &&
            (slot.key_xor_data.load(kRelaxed) ^ data) == candidate.key) {
            const auto current = unpack_tt_entry(candidate.key, data);
            if (candidate.depth > current.depth ||
                (candidate.depth == current.depth &&
                 candidate.bound == Bound::Exact)) {
                if (candidate.best_move.from == candidate.best_move.to) {
                    // No real best move (e.g. a fail-low node); keep the
                    // previously known one for move ordering.
                    candidate.best_move = current.best_move;
                }
                write(slot, candidate);
            }
            return;
        }
    }

    Slot* replacement = nullptr;
    TTEntry replacement_entry;
    for (auto& slot : bucket.slots) {
        const auto data = slot.data.load(kRelaxed);
        if (generation_of(data) != generation_) {
            write(slot, candidate);
            return;
        }
        const auto current = unpack_tt_entry(0, data);
        if (replacement == nullptr || current.depth < replacement_entry.depth ||
            (current.depth == replacement_entry.depth &&
             current.bound != Bound::Exact &&
             replacement_entry.bound == Bound::Exact)) {
            replacement = &slot;
            replacement_entry = current;
        }
    }
    if (replacement != nullptr) {
        write(*replacement, candidate);
    }
}

std::size_t TranspositionTable::capacity() const noexcept {
    return bucket_count_ * kBucketSize;
}

}  // namespace search
