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
namespace v3 {
struct Network;
}  // namespace v3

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
// Most output buckets (material layer stacks) a v2 network may declare.
inline constexpr std::size_t kMaxOutputBuckets = 8;

// Output bucket of a position with `non_king_pieces` non-king pieces (the
// HalfKP feature count of either perspective, i.e. popcount(occupied) - 2):
// min(buckets - 1, (popcount(occupied) - 1) * buckets / 32). With 8 buckets
// this is the usual (popcount(occupied) - 1) / 4, so 32 pieces use bucket 7
// and bare kings bucket 0; a single-bucket (v1) network always uses bucket 0.
constexpr std::size_t output_bucket(std::size_t non_king_pieces,
                                    std::size_t buckets) noexcept {
    const auto bucket = (non_king_pieces + 1U) * buckets / 32U;
    return bucket < buckets ? bucket : buckets - 1U;
}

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

    // Output buckets: the dense stack after the shared accumulator (linear1,
    // linear1_bias, linear2, linear2_bias, output and the output bias) is
    // replicated per bucket, and evaluation uses the stack of
    // output_bucket(non-king pieces, output_buckets). Each dense vector above
    // holds output_buckets copies, bucket-major (bucket b's linear1 starts at
    // b * hidden_size * 2 * accumulator_size). With one bucket (v1) the
    // layout is unchanged, output_bias is the output bias and
    // bucket_output_bias is empty; with more, bucket_output_bias holds one
    // bias per bucket and output_bias is unused.
    std::size_t output_buckets = 1;
    std::vector<float> bucket_output_bias;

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
    // A weight-format v3 network (nnue/v3.hpp). parameters() then holds only
    // the dimensions (feature_count 22528, accumulator_size L, hidden_size
    // 32, output_buckets, output_scale) and no weights.
    static NnueNetwork from_v3(std::shared_ptr<const v3::Network> network);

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
    // The v3 network, or null for v1/v2 networks.
    const v3::Network* v3() const noexcept { return v3_.get(); }

private:
    friend class Accumulator;

    explicit NnueNetwork(NetworkParameters parameters);
    NnueNetwork(NetworkParameters parameters,
                std::shared_ptr<const v3::Network> v3);

    NetworkParameters parameters_;
    // Immutable integer form shared by copies; null for float networks.
    std::shared_ptr<const IntegerNetwork> integer_;
    // linear2 transposed for the second dense layer (see dense_columns).
    std::vector<float> linear2_columns_;
    // Immutable v3 network shared by copies; null for v1/v2.
    std::shared_ptr<const v3::Network> v3_;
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
