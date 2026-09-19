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

// The unquantized reference path uses the same raw output units as the
// Python model. Task 5.3 owns the production quantized-file scale.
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
    // Load the interim whitespace-delimited float reference format used by
    // Task 5.2. Its magic is chess-engine-nnue-f32-v1; Task 5.3 replaces it
    // with the versioned little-endian production format.
    static NnueNetwork load(const std::filesystem::path& weights);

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
