#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <type_traits>
#include <vector>

#include "chess/move.hpp"
#include "chess/position.hpp"
#include "nnue/nnue.hpp"
#include "nnue/v3.hpp"

namespace nnue {

using FeatureIndex = std::uint32_t;

inline constexpr std::size_t kMaxActiveFeatures = 64;
inline constexpr float kAccumulatorTolerance = 1.0e-5F;
// Snapshot capacity reserved by the first rebuild when none was reserved
// explicitly; searches reserve their own capacity before timing starts.
inline constexpr std::size_t kDefaultSnapshotCapacity = 256;

struct FeatureList {
    std::array<FeatureIndex, kMaxActiveFeatures> indices{};
    std::size_t size = 0;
    chess::Square king_square = 0;
};

FeatureIndex feature_index(chess::Square king_square, int relative_color,
                           chess::PieceType piece_type,
                           chess::Square piece_square);

class Accumulator {
public:
    Accumulator() = default;
    explicit Accumulator(const NnueNetwork& network) noexcept;
    explicit Accumulator(std::shared_ptr<const NnueNetwork> network) noexcept;

    void rebuild(const chess::Position& position);
    void update(const chess::Position& before, chess::Move move,
                const chess::Position& after);
    void update(const chess::Position& after, chess::Move move,
                const chess::StateInfo& state);
    void restore(const chess::Position& before, chess::Move move,
                 const chess::StateInfo& state);
    bool equals_rebuild(const chess::Position& position) const;
    // Preallocates the parent-snapshot stack used by the StateInfo
    // update/restore pair (and, for integer networks, the king-move refresh
    // cache), so later updates never allocate while the update depth stays
    // within `count`.
    void reserve_snapshots(std::size_t count);
    bool is_compatible(const NnueNetwork& network) const noexcept;

    // True when bound to an integer-inference network: values are then held
    // as int32 sums of int16 weights (integer_values), and values() is empty.
    bool is_integer() const noexcept { return integer_ != nullptr; }
    // Float accumulator values (float networks only; empty otherwise).
    std::span<const float> values(chess::Color color) const noexcept;
    // Integer accumulator values in transformer-scale units (integer networks
    // only; empty otherwise).
    std::span<const std::int32_t> integer_values(
        chess::Color color) const noexcept;
    // True when bound to a weight-format v3 network: values are then int16
    // HalfKAv2_hm sums (v3_values), and values()/integer_values() are empty.
    bool is_v3() const noexcept { return v3_ != nullptr; }
    std::span<const std::int16_t> v3_values(chess::Color color) const noexcept;
    // Non-king pieces (popcount(occupied) - 2) of the position held; selects
    // the output bucket of a bucketed network.
    std::size_t non_king_pieces() const noexcept {
        return depth_ == 0U ? root_pieces_ : stack_pieces_[depth_ - 1U];
    }

private:
    friend class NnueNetwork;

    const NnueNetwork* network_ = nullptr;
    const IntegerNetwork* integer_ = nullptr;
    const v3::Network* v3_ = nullptr;
    std::shared_ptr<const NnueNetwork> network_owner_;
    std::weak_ptr<const NetworkIdentity> network_identity_;
    // Width of one perspective, fixed when the accumulator is bound to a
    // network.
    std::size_t accumulator_size_ = kDefaultAccumulatorSize;
    using Features = std::array<FeatureList, 2>;
    // Each perspective's own king square.
    using Kings = std::array<chess::Square, 2>;
    // Snapshot stack: the root holds the rebuilt state and stack slot
    // [0, depth_) the states after each StateInfo update. A slot stores both
    // perspectives' king squares plus 2 * accumulator_size_ contiguous values
    // (white then black), so its size follows the loaded network: a 256
    // network keeps 2 KiB of values per snapshot, a 512 network uses 4 KiB.
    // Values are float for float networks and int32 for integer networks;
    // only the matching arrays are used. update writes the child slot as
    // parent + delta in one pass; restore just pops, so it is bit-exact and
    // incremental float drift never crosses sibling subtrees.
    //
    // Sorted feature lists are kept for the root only (root_features_): the
    // Position-pair update and the snapshot-less restore edit them, and
    // equals_rebuild compares them. Stack slots need only the king squares
    // to form a move's feature delta, so updates copy no feature lists.
    Features root_features_{};
    Kings root_kings_{};
    std::array<float, 2U * kMaxAccumulatorSize> root_values_{};
    std::array<std::int32_t, 2U * kMaxAccumulatorSize>
        root_integers_{};
    std::vector<Kings> stack_kings_;
    // Non-king piece count of the root and of each stack slot.
    std::uint8_t root_pieces_ = 0;
    std::vector<std::uint8_t> stack_pieces_;
    std::vector<float> stack_values_;
    std::vector<std::int32_t> stack_integers_;
    std::size_t depth_ = 0;

    // King-move refresh cache, integer networks with the full HalfKP
    // feature set only (exact sums, so a cached refresh equals a rebuild):
    // per perspective and own king square, the integer values of the last
    // refresh there and the 10 non-king piece bitboards they were built
    // from (color-major, pawn..queen). A refresh adds and removes only the
    // pieces that differ from the entry, instead of summing about 30 rows.
    // Entries start as the bias with no pieces. Empty when unused.
    static constexpr std::size_t kRefreshSlots = 2U * 64U;
    using RefreshPieces = std::array<chess::Bitboard, 10>;
    std::vector<std::int32_t> refresh_values_;
    std::vector<RefreshPieces> refresh_pieces_;

    // v3 state (v3_ != nullptr). Snapshot d (0 is the root) holds white then
    // black int16 values at v3_values_[d * 2L]; kings and piece counts use
    // the shared root/stack arrays above. Every root operation (rebuild,
    // Position-pair update, snapshot-less restore) refreshes from the
    // position, so no feature lists are kept.
    //
    // King-bucket refresh cache: per perspective and king bucket (32), the
    // values of the last refresh there and the 11 plane bitboards (own P..Q,
    // their P..Q, both kings) they were built from, in the perspective's
    // oriented and mirrored square space. Mirror-image king squares share a
    // bucket and, in that space, the same features, so they share an entry.
    // Entries start as the bias with no pieces. Empty when unused (one-off
    // accumulators without reserve_snapshots refresh from scratch).
    using V3Planes = std::array<chess::Bitboard, 11>;
    std::vector<std::int16_t> v3_values_;
    std::vector<std::int16_t> v3_cache_values_;
    std::vector<V3Planes> v3_cache_planes_;

    std::int16_t* v3_current(std::size_t perspective) noexcept {
        return v3_values_.data() + (depth_ * 2U + perspective) * accumulator_size_;
    }
    const std::int16_t* v3_current(std::size_t perspective) const noexcept {
        return v3_values_.data() + (depth_ * 2U + perspective) * accumulator_size_;
    }
    void v3_ensure_slots(std::size_t depth);
    void v3_refresh(std::size_t perspective, const chess::Position& position);
    void v3_refresh_root(const chess::Position& position);
    void v3_apply_move(const chess::Position& position, chess::Move move,
                       const chess::StateInfo& state);
    bool v3_equals_rebuild(const chess::Position& position) const;

    std::uint8_t& current_pieces() noexcept {
        return depth_ == 0U ? root_pieces_ : stack_pieces_[depth_ - 1U];
    }
    Kings& current_kings() noexcept {
        return depth_ == 0U ? root_kings_ : stack_kings_[depth_ - 1U];
    }
    const Kings& current_kings() const noexcept {
        return depth_ == 0U ? root_kings_ : stack_kings_[depth_ - 1U];
    }
    // Both perspectives' values at snapshot `depth` (0 is the root).
    template <class T>
    T* block(std::size_t depth) noexcept {
        if constexpr (std::is_same_v<T, float>) {
            return depth == 0U ? root_values_.data()
                               : stack_values_.data() +
                                     (depth - 1U) * 2U * accumulator_size_;
        } else {
            return depth == 0U ? root_integers_.data()
                               : stack_integers_.data() +
                                     (depth - 1U) * 2U * accumulator_size_;
        }
    }
    template <class T>
    const T* block(std::size_t depth) const noexcept {
        return const_cast<Accumulator*>(this)->block<T>(depth);
    }
    template <class T>
    T* current_values(std::size_t perspective) noexcept {
        return block<T>(depth_) + perspective * accumulator_size_;
    }
    template <class T>
    const T* current_values(std::size_t perspective) const noexcept {
        return block<T>(depth_) + perspective * accumulator_size_;
    }

    static FeatureList collect_features(const chess::Position& position,
                                        chess::Color perspective);
    void rebuild_unreserved(const chess::Position& position);
    void rebuild_perspective(std::size_t perspective,
                             const FeatureList& features);
    void allocate_refresh_cache();
    void refresh_perspective(std::size_t perspective,
                             const chess::Position& position);
    template <class T>
    void compute_perspective(std::size_t perspective,
                             const FeatureList& features, T* out) const;
    void add_transformer_row(std::size_t perspective,
                             FeatureIndex index, float sign);
    void apply_move(const chess::Position& position, chess::Move move,
                    const chess::StateInfo& state, bool reverse,
                    bool from_parent);
    template <class T>
    void apply_delta(std::size_t perspective, const FeatureIndex* indices,
                     const bool* adds, std::size_t count, bool from_parent);
    void require_live_network() const;
    static bool same_features(const FeatureList& lhs,
                              const FeatureList& rhs) noexcept;
};

}  // namespace nnue
