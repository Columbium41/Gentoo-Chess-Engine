#pragma once

#include <cstddef>
#include <filesystem>
#include <vector>

#include "chess/position.hpp"

namespace nnue {

using Score = int;

inline constexpr std::size_t kFeatureCount = 40960;
inline constexpr std::size_t kAccumulatorSize = 256;
inline constexpr std::size_t kHiddenSize = 32;

// The model emits normalized evaluator units. output_scale converts those
// units to the integer runtime score, always from the side-to-move view.
inline constexpr float kDefaultOutputScale = 1.0F;

struct NetworkParameters {
    std::size_t feature_count = kFeatureCount;
    std::size_t accumulator_size = kAccumulatorSize;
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
};

class NnueNetwork {
public:
    // Load either the Task 5.2 text fixture or the Task 5.3 binary format.
    static NnueNetwork load(const std::filesystem::path& weights);
    static NnueNetwork from_parameters(NetworkParameters parameters);

    Score evaluate(const chess::Position& position) const;
    float evaluate_float(const chess::Position& position) const;

    const NetworkParameters& parameters() const noexcept {
        return parameters_;
    }

private:
    explicit NnueNetwork(NetworkParameters parameters);

    NetworkParameters parameters_;
};

}  // namespace nnue
