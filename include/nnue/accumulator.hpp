#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

#include "chess/move.hpp"
#include "chess/position.hpp"
#include "nnue/nnue.hpp"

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
    // update/restore pair, so later updates never allocate while the
    // update depth stays within `count`.
    void reserve_snapshots(std::size_t count);
    bool is_compatible(const NnueNetwork& network) const noexcept;

    std::span<const float> values(chess::Color color) const noexcept;
    std::span<const FeatureIndex> features(chess::Color color) const noexcept;

private:
    const NnueNetwork* network_ = nullptr;
    std::shared_ptr<const NnueNetwork> network_owner_;
    std::weak_ptr<const NetworkIdentity> network_identity_;
    std::size_t accumulator_size_ = kAccumulatorSize;
    struct State {
        std::array<FeatureList, 2> features{};
        std::array<std::array<float, kAccumulatorSize>, 2> values{};
    };
    // Snapshot stack: root_ is the rebuilt state and stack_[0, depth_) hold
    // the states after each StateInfo update. update copies the parent into
    // the next slot and applies the delta there; restore just pops, so it is
    // bit-exact and incremental float drift never crosses sibling subtrees.
    State root_{};
    std::vector<State> stack_;
    std::size_t depth_ = 0;

    State& current() noexcept {
        return depth_ == 0U ? root_ : stack_[depth_ - 1U];
    }
    const State& current() const noexcept {
        return depth_ == 0U ? root_ : stack_[depth_ - 1U];
    }

    static FeatureList collect_features(const chess::Position& position,
                                        chess::Color perspective);
    void rebuild_perspective(std::size_t perspective,
                             const FeatureList& features);
    void compute_perspective(std::size_t perspective,
                             const FeatureList& features,
                             std::array<float, kAccumulatorSize>& out) const;
    void add_transformer_row(std::size_t perspective,
                             FeatureIndex index, float sign);
    void add_feature(std::size_t perspective, FeatureIndex index);
    void remove_feature(std::size_t perspective, FeatureIndex index);
    void apply_move(const chess::Position& position, chess::Move move,
                    const chess::StateInfo& state, bool reverse);
    void require_live_network() const;
    static bool same_features(const FeatureList& lhs,
                              const FeatureList& rhs) noexcept;
};

}  // namespace nnue
