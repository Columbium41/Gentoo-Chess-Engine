#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <vector>

#include "chess/position.hpp"

namespace nnue {

using Score = int;

class Accumulator;
struct NetworkIdentity {};

inline constexpr std::size_t kFeatureCount = 40960;
// Accumulator width of the champion network and of default-constructed
// parameters.
inline constexpr std::size_t kDefaultAccumulatorSize = 256;
// Widest supported accumulator (the 512 networks); any width in
// [1, kMaxAccumulatorSize] loads, and fixed buffers are sized for this bound.
inline constexpr std::size_t kMaxAccumulatorSize = 512;
// Widest supported hidden layer.
inline constexpr std::size_t kHiddenSize = 32;
inline constexpr Score kNormalScoreLimit = 10000;

// The model emits normalized evaluator units. output_scale converts those
// units to the integer runtime score, always from the side-to-move view.
inline constexpr float kDefaultOutputScale = 1.0F;

struct NetworkParameters {
    std::size_t feature_count = kFeatureCount;
    std::size_t accumulator_size = kDefaultAccumulatorSize;
    std::size_t hidden_size = kHiddenSize;
    float output_scale = kDefaultOutputScale;

    std::vector<float> white_bias;
    std::vector<float> black_bias;
    std::vector<float> white_transformer;
    std::vector<float> black_transformer;
    std::vector<float> linear1;
    std::vector<float> linear1_bias;
    std::vector<float> linear2;
    std::vector<float> linear2_bias;
    std::vector<float> output;
    float output_bias = 0.0F;

    // Quantization scales of a v1 weight file (set by WeightFile::load), or
    // 0 when unknown. When every bias/transformer value is exactly
    // float(int16) * transformer_scale and every linear1 value is exactly
    // float(int16) * dense_scale, the network runs integer inference (see
    // IntegerNetwork); otherwise it uses the float path.
    float transformer_scale = 0.0F;
    float dense_scale = 0.0F;
};

struct IntegerNetwork;

// Shared validation for public construction and decoded v1 parameters.
void validate_parameters(const NetworkParameters& parameters,
                         bool allow_reduced_feature_fixture = false);

class NnueNetwork {
public:
    // Load either the Task 5.2 text fixture or the Task 5.3 binary format.
    static NnueNetwork load(const std::filesystem::path& weights);
    static NnueNetwork from_parameters(NetworkParameters parameters);

    Score evaluate(const chess::Position& position) const;
    float evaluate_float(const chess::Position& position) const;
    Score evaluate(const Accumulator& accumulator,
                   chess::Color side_to_move) const;
    float evaluate_float(const Accumulator& accumulator,
                         chess::Color side_to_move) const;

    NnueNetwork(const NnueNetwork& other);
    NnueNetwork& operator=(const NnueNetwork& other);
    NnueNetwork(NnueNetwork&& other);
    NnueNetwork& operator=(NnueNetwork&& other);

    const NetworkParameters& parameters() const noexcept {
        return parameters_;
    }
    // Process-unique, nonzero revision. Construction, copy/move assignment,
    // and being moved from all assign a fresh value, so caches keyed by it
    // (e.g. search TT invalidation) never reuse scores from replaced contents.
    std::uint64_t revision() const noexcept { return revision_; }
    // True when evaluation uses the integer accumulator and first layer.
    bool uses_integer_inference() const noexcept {
        return integer_ != nullptr;
    }

private:
    friend class Accumulator;

    explicit NnueNetwork(NetworkParameters parameters);

    NetworkParameters parameters_;
    // Immutable integer form shared by copies; null for float networks.
    std::shared_ptr<const IntegerNetwork> integer_;
    // linear2 transposed for the second dense layer (see dense_columns).
    std::vector<float> linear2_columns_;
    std::shared_ptr<const NetworkIdentity> identity_;
    std::uint64_t revision_ = 0;
};

// Test-only reference: the original scalar evaluation (per-element
// accumulator finiteness checks, one serial sum per dense row). The engine
// never calls it; equivalence tests compare the fast path against it. For an
// integer accumulator it runs on the exact sums times the transformer scale.
float reference_evaluate_float(const NnueNetwork& network,
                               const Accumulator& accumulator,
                               chess::Color side_to_move);

}  // namespace nnue
