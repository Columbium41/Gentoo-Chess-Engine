#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

#include "chess/move.hpp"
#include "chess/position.hpp"
#include "nnue/nnue.hpp"

namespace nnue {

using FeatureIndex = std::uint32_t;

inline constexpr std::size_t kMaxActiveFeatures = 64;
inline constexpr float kAccumulatorTolerance = 1.0e-5F;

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
    bool is_compatible(const NnueNetwork& network) const noexcept;

    std::span<const float> values(chess::Color color) const noexcept;
    std::span<const FeatureIndex> features(chess::Color color) const noexcept;

private:
    const NnueNetwork* network_ = nullptr;
    std::shared_ptr<const NnueNetwork> network_owner_;
    std::weak_ptr<const NetworkIdentity> network_identity_;
    std::size_t accumulator_size_ = kAccumulatorSize;
    std::array<FeatureList, 2> features_{};
    std::array<std::array<float, kAccumulatorSize>, 2> values_{};
    std::array<std::array<double, kAccumulatorSize>, 2> precise_values_{};

    static FeatureList collect_features(const chess::Position& position,
                                        chess::Color perspective);
    void rebuild_perspective(std::size_t perspective,
                             const FeatureList& features);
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
