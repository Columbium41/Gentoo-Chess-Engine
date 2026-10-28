#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "nnue/nnue.hpp"

namespace nnue {

// Integer form of a network whose transformer and first dense layer are the
// v1 int16 values times a known scale (NetworkParameters::transformer_scale
// and dense_scale). Built once per network and shared, read-only, by copies.
//
// Accumulator: bias + sum of active transformer rows, held as int32. For the
// shipped networks the bound over legal positions (30 non-king pieces, the
// largest same-sign row entry per square) reaches about 75,000 in a single
// channel, well past int16, so int16 storage could overflow. int32 cannot:
// the bias plus at most kMaxActiveFeatures (64) int16 rows is below 2^22.
//
// First dense layer: input x = clamp(S, 0, input_limit), where
// input_limit * transformer_scale == 1 (to float rounding), so x * scale is
// the float path's clamp(value, 0, 1). The product sum is computed exactly:
// int16 weight times int16 input in int32 partial sums of at most
// `chunk` products (chunk * max|weight| * input_limit <= INT32_MAX), then
// added into int64 totals. Each hidden value is bias + exact sum * unit,
// rounded once to float; the remaining layers (32x32 and the output) stay
// float. Zero inputs (about half after the clamp) are skipped.
//
// Fast first-layer form (`modular_halves`): when, for every hidden row and
// each half of the input (side to move, other side), the row's weight L1
// norm times input_limit is below 2^32, that half's sum lies in a known
// interval [half_low, half_low + width] with width < 2^32. Its value mod 2^32
// (uint32 lanes, wrapping) then determines it exactly, so the sum needs no
// chunking or int64 lanes. Networks failing the check use the chunked path.
//
// Not bit-identical to the float path: that path rounds every float add of
// the accumulator (so even its incremental and refreshed values differ by
// float rounding), while these sums are exact. Over the shipped networks the
// runtime-unit difference is below 1e-4.
struct IntegerNetwork {
    // Hidden width every first-layer column is padded to, so the inner loop
    // has a constant trip count.
    static constexpr std::size_t kColumn = kHiddenSize;

    std::size_t accumulator_size = 0;
    std::size_t hidden_size = 0;
    std::size_t output_buckets = 1;
    // transformer_scale * dense_scale in double: one hidden-layer unit.
    double linear1_unit = 0.0;
    std::int16_t input_limit = 0;
    std::size_t chunk = 0;

    std::array<std::vector<std::int16_t>, 2> bias;
    std::array<std::vector<std::int16_t>, 2> transformer;
    // linear1 transposed to [bucket][input][kColumn], zero-padded past
    // hidden_size; a v1 network has one bucket. `chunk` covers the largest
    // weight of every bucket.
    std::vector<std::int16_t> linear1_columns;
    // See "Fast first-layer form" above; it is used only when every bucket
    // passes the check. half_low[bucket][half][row] is input_limit times the
    // sum of the row's negative weights in that half.
    bool modular_halves = false;
    std::array<std::array<std::array<std::int64_t, kColumn>, 2>,
               kMaxOutputBuckets>
        half_low{};

    // Returns null unless every transformer value is exactly
    // float(int16) * transformer_scale, every linear1 value is exactly
    // float(int16) * dense_scale, and 1 / transformer_scale is an integer
    // that fits int16 (to float rounding).
    static std::shared_ptr<const IntegerNetwork> build(
        const NetworkParameters& parameters);
};

// Exact first-layer sums of `bucket` (before linear1_bias, in units of
// linear1_unit) for accumulator values `first` (side to move) and `second`,
// each accumulator_size long: totals[r] = sum over inputs i of
// linear1[r][i] * clamp(value_i, 0, input_limit), r < kColumn (rows past
// hidden_size are zero). Evaluation uses it; the SIMD kernels and the scalar
// path compute it exactly, so their results are equal.
void first_layer_sums(const IntegerNetwork& network, std::size_t bucket,
                      const std::int32_t* first, const std::int32_t* second,
                      std::int64_t* totals) noexcept;

}  // namespace nnue
