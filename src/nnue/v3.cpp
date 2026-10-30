#include "nnue/v3.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>

#include "nnue/nnue.hpp"
#include "nnue/simd.hpp"

namespace nnue::v3 {

namespace {

static_assert(padded_inputs(kMaxAccumulatorSize) == kMaxAccumulatorSize);
static_assert(kFc1PaddedInputs % kInputBlock == 0U);

// ---- Scalar reference kernels (always compiled) ----

void scalar_pairwise(const std::int16_t* acc, std::size_t half,
                     std::uint8_t* out) noexcept {
    for (std::size_t index = 0; index < half; ++index) {
        const int a = std::clamp(static_cast<int>(acc[index]), 0, 127);
        const int b = std::clamp(static_cast<int>(acc[index + half]), 0, 127);
        out[index] = static_cast<std::uint8_t>((a * b) >> 7);
    }
}

void scalar_affine(const std::int8_t* weights, const std::int32_t* bias,
                   const std::uint8_t* x, std::size_t rows, std::size_t cols,
                   std::int32_t* out) noexcept {
    for (std::size_t row = 0; row < rows; ++row) {
        std::int32_t sum = bias[row];
        const std::int8_t* w = weights + row * cols;
        for (std::size_t c = 0; c < cols; ++c) {
            sum += static_cast<std::int32_t>(w[c]) *
                   static_cast<std::int32_t>(x[c]);
        }
        out[row] = sum;
    }
}

struct Kernels {
    void (*pairwise)(const std::int16_t*, std::size_t, std::uint8_t*) noexcept;
    void (*affine)(const std::int8_t*, const std::int32_t*,
                   const std::uint8_t*, std::size_t, std::size_t,
                   std::int32_t*) noexcept;
};

constexpr Kernels kScalarKernels{scalar_pairwise, scalar_affine};
#if CHESS_NNUE_SIMD_KERNELS
constexpr Kernels kSimdKernels{simd::pairwise_u8, simd::affine_i8u8};
#else
constexpr Kernels kSimdKernels = kScalarKernels;
#endif

template <const Kernels& K>
std::int32_t forward_with(const Network& network, const std::int16_t* stm,
                          const std::int16_t* nstm,
                          std::size_t bucket) noexcept {
    const auto size = network.accumulator_size;
    const auto half = size / 2U;
    const auto padded = network.padded_inputs;
    const auto& stack = network.stacks[bucket];

    alignas(64) std::array<std::uint8_t, kMaxAccumulatorSize> x;
    K.pairwise(stm, half, x.data());
    K.pairwise(nstm, half, x.data() + half);
    std::fill(x.begin() + static_cast<std::ptrdiff_t>(size),
              x.begin() + static_cast<std::ptrdiff_t>(padded), std::uint8_t{0});

    alignas(64) std::array<std::int32_t, kFc0Outputs> h;
    K.affine(stack.fc0_weight.data(), stack.fc0_bias.data(), x.data(),
             kFc0Outputs, padded, h.data());
    const std::int32_t skip = h[kFc0Outputs - 1U];

    alignas(64) std::array<std::uint8_t, kFc1PaddedInputs> z{};
    constexpr std::size_t kActive = kFc0Outputs - 1U;  // 15
    for (std::size_t k = 0; k < kActive; ++k) {
        const std::int32_t clipped = std::clamp(h[k], 0, kOutputUnit);
        z[k] = static_cast<std::uint8_t>((clipped * clipped) >> 19);
        z[kActive + k] = static_cast<std::uint8_t>(std::clamp(h[k] >> 6, 0, 127));
    }

    alignas(64) std::array<std::int32_t, kFc1Outputs> a;
    K.affine(stack.fc1_weight.data(), stack.fc1_bias.data(), z.data(),
             kFc1Outputs, kFc1PaddedInputs, a.data());
    alignas(64) std::array<std::uint8_t, kFc1Outputs> g;
    for (std::size_t m = 0; m < kFc1Outputs; ++m) {
        g[m] = static_cast<std::uint8_t>(std::clamp(a[m] >> 6, 0, 127));
    }

    std::int32_t out = 0;
    K.affine(stack.fc2_weight.data(), &stack.fc2_bias, g.data(), 1U,
             kFc1Outputs, &out);
    return out + skip;
}

// splitmix64, so random networks are the same on every platform.
struct Random {
    std::uint64_t state;

    std::uint64_t next() noexcept {
        std::uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31U);
    }
    std::int32_t range(std::int32_t low, std::int32_t high) noexcept {
        return low + static_cast<std::int32_t>(
                         next() % static_cast<std::uint64_t>(high - low + 1));
    }
};

[[noreturn]] void invalid(const std::string& detail) {
    throw std::invalid_argument("NNUE v3 network: " + detail);
}

}  // namespace

void validate(const Network& network) {
    const auto size = network.accumulator_size;
    if (size < kMinAccumulatorSize || size > kMaxAccumulatorSize ||
        size % 2U != 0U) {
        invalid("accumulator width " + std::to_string(size) +
                " is not even in [16, 1024]");
    }
    if (network.padded_inputs != padded_inputs(size)) {
        invalid("padded input width does not match the accumulator width");
    }
    if (network.output_buckets == 0U ||
        network.output_buckets > kMaxOutputBuckets ||
        network.stacks.size() != network.output_buckets) {
        invalid("output bucket count is not in [1, 8]");
    }
    if (!(network.output_scale > 0.0F) ||
        !(network.output_scale < std::numeric_limits<float>::infinity())) {
        invalid("output scale is invalid");
    }
    if (network.ft_bias.size() != size ||
        network.ft_weight.size() != kFeatureCount * size) {
        invalid("transformer dimensions do not match");
    }
    const auto bias_ok = [](std::int32_t bias) {
        return bias >= -kMaxDenseBias && bias <= kMaxDenseBias;
    };
    const auto weight_ok = [](std::int8_t weight) { return weight != -128; };
    for (std::size_t bucket = 0; bucket < network.stacks.size(); ++bucket) {
        const auto& stack = network.stacks[bucket];
        const auto where = " in bucket " + std::to_string(bucket);
        if (stack.fc0_weight.size() != kFc0Outputs * network.padded_inputs) {
            invalid("fc0 dimensions do not match" + where);
        }
        if (!std::all_of(stack.fc0_bias.begin(), stack.fc0_bias.end(),
                         bias_ok) ||
            !std::all_of(stack.fc1_bias.begin(), stack.fc1_bias.end(),
                         bias_ok) ||
            !bias_ok(stack.fc2_bias)) {
            invalid("dense bias magnitude exceeds 2^28" + where);
        }
        if (!std::all_of(stack.fc0_weight.begin(), stack.fc0_weight.end(),
                         weight_ok) ||
            !std::all_of(stack.fc1_weight.begin(), stack.fc1_weight.end(),
                         weight_ok) ||
            !std::all_of(stack.fc2_weight.begin(), stack.fc2_weight.end(),
                         weight_ok)) {
            invalid("dense weight -128 is outside [-127, 127]" + where);
        }
        for (std::size_t row = 0; row < kFc0Outputs; ++row) {
            for (std::size_t c = size; c < network.padded_inputs; ++c) {
                if (stack.fc0_weight[row * network.padded_inputs + c] != 0) {
                    invalid("fc0 padding is not zero" + where);
                }
            }
        }
        for (std::size_t row = 0; row < kFc1Outputs; ++row) {
            for (std::size_t c = kFc1Inputs; c < kFc1PaddedInputs; ++c) {
                if (stack.fc1_weight[row * kFc1PaddedInputs + c] != 0) {
                    invalid("fc1 padding is not zero" + where);
                }
            }
        }
    }

    // Overflow bound of spec section 3: per channel, |bias| plus the 32
    // largest |weight| over all features. Each channel keeps its current
    // top 32 (unsorted) and their minimum; most rows are rejected by one
    // comparison.
    constexpr std::size_t kTop = kMaxActiveFeatures;
    std::vector<std::array<std::int32_t, kTop>> top(size);
    std::vector<std::int32_t> top_min(size, 0);
    for (auto& entry : top) {
        entry.fill(0);
    }
    for (std::size_t feature = 0; feature < kFeatureCount; ++feature) {
        const std::int16_t* row = network.ft_weight.data() + feature * size;
        for (std::size_t channel = 0; channel < size; ++channel) {
            const auto magnitude = std::abs(static_cast<std::int32_t>(row[channel]));
            if (magnitude <= top_min[channel]) {
                continue;
            }
            auto& entry = top[channel];
            auto smallest = std::min_element(entry.begin(), entry.end());
            *smallest = magnitude;
            top_min[channel] = *std::min_element(entry.begin(), entry.end());
        }
    }
    for (std::size_t channel = 0; channel < size; ++channel) {
        std::int64_t bound =
            std::abs(static_cast<std::int64_t>(network.ft_bias[channel]));
        for (const auto value : top[channel]) {
            bound += value;
        }
        if (bound > 32767) {
            invalid("transformer channel " + std::to_string(channel) +
                    " can overflow int16 (|bias| + 32 largest |weight| = " +
                    std::to_string(bound) + " > 32767)");
        }
    }
}

void update_rows_scalar(std::int16_t* out, const std::int16_t* in,
                        const std::int16_t* const* subs, std::size_t sub_count,
                        const std::int16_t* const* adds, std::size_t add_count,
                        std::size_t size) noexcept {
    for (std::size_t channel = 0; channel < size; ++channel) {
        int value = in[channel];
        for (std::size_t row = 0; row < sub_count; ++row) {
            value -= subs[row][channel];
        }
        for (std::size_t row = 0; row < add_count; ++row) {
            value += adds[row][channel];
        }
        out[channel] = static_cast<std::int16_t>(value);
    }
}

void update_rows(std::int16_t* out, const std::int16_t* in,
                 const std::int16_t* const* subs, std::size_t sub_count,
                 const std::int16_t* const* adds, std::size_t add_count,
                 std::size_t size) noexcept {
#if CHESS_NNUE_SIMD_KERNELS
    simd::update_rows_i16(out, in, subs, sub_count, adds, add_count, size);
#else
    update_rows_scalar(out, in, subs, sub_count, adds, add_count, size);
#endif
}

void refresh(const Network& network, const chess::Position& position,
             chess::Color perspective, std::int16_t* out) {
    const auto occupied = position.occupancy();
    if (std::popcount(occupied) > static_cast<int>(kMaxActiveFeatures)) {
        throw std::invalid_argument(
            "NNUE v3 position has more than 32 pieces");
    }
    const auto king_board = position.pieces(perspective, chess::PieceType::King);
    if (king_board == 0U) {
        throw std::invalid_argument(
            "NNUE position has no king for a perspective");
    }
    const auto frame = king_frame(
        perspective, static_cast<chess::Square>(std::countr_zero(king_board)));
    std::array<const std::int16_t*, kMaxActiveFeatures> rows;
    std::size_t count = 0;
    for (auto remaining = occupied; remaining != 0U;
         remaining &= remaining - 1U) {
        const auto square =
            static_cast<chess::Square>(std::countr_zero(remaining));
        rows[count++] = network.row(feature_index(
            frame, perspective, position.piece_at(square), square));
    }
    update_rows(out, network.ft_bias.data(), nullptr, 0U, rows.data(), count,
                network.accumulator_size);
#ifndef NDEBUG
    // validate() guarantees the int16 sums cannot overflow; check it.
    for (std::size_t channel = 0; channel < network.accumulator_size;
         ++channel) {
        std::int32_t sum = network.ft_bias[channel];
        for (std::size_t index = 0; index < count; ++index) {
            sum += rows[index][channel];
        }
        assert(sum >= -32768 && sum <= 32767 && sum == out[channel]);
    }
#endif
}

std::int32_t forward(const Network& network, const std::int16_t* stm,
                     const std::int16_t* nstm, std::size_t bucket) noexcept {
    return forward_with<kSimdKernels>(network, stm, nstm, bucket);
}

std::int32_t forward_scalar(const Network& network, const std::int16_t* stm,
                            const std::int16_t* nstm,
                            std::size_t bucket) noexcept {
    return forward_with<kScalarKernels>(network, stm, nstm, bucket);
}

float runtime_units(const Network& network, std::int32_t out) noexcept {
    const float y = static_cast<float>(out) / static_cast<float>(kOutputUnit);
    return y * network.output_scale;
}

std::int32_t evaluate_out(const Network& network,
                          const chess::Position& position) {
    alignas(64) std::array<std::int16_t, kMaxAccumulatorSize> stm;
    alignas(64) std::array<std::int16_t, kMaxAccumulatorSize> nstm;
    const auto side = position.side_to_move();
    refresh(network, position, side, stm.data());
    refresh(network, position, chess::opposite(side), nstm.data());
    const auto pieces = static_cast<std::size_t>(std::popcount(position.occupancy()));
    const auto bucket =
        output_bucket(pieces >= 2U ? pieces - 2U : 0U, network.output_buckets);
    return forward(network, stm.data(), nstm.data(), bucket);
}

Network random_network(std::uint64_t seed, std::size_t accumulator_size,
                       std::size_t output_buckets) {
    Random random{seed ^ 0x76335F72616E64ULL};
    Network network;
    network.accumulator_size = accumulator_size;
    network.padded_inputs = padded_inputs(accumulator_size);
    network.output_buckets = output_buckets;
    network.output_scale = 100.0F;
    // |bias| <= 96 and |weight| <= 64: 96 + 32 * 64 = 2144, far inside the
    // bound, with accumulators spread across the [0, 127] clamp.
    network.ft_bias.resize(accumulator_size);
    for (auto& value : network.ft_bias) {
        value = static_cast<std::int16_t>(random.range(-32, 96));
    }
    network.ft_weight.resize(kFeatureCount * accumulator_size);
    for (auto& value : network.ft_weight) {
        value = static_cast<std::int16_t>(random.range(-64, 64));
    }
    // fc0 weights scaled with 1 / sqrt(L) so h spans negative values, the
    // [0, 8128] clip and beyond; a few extremes per tensor.
    double root = 1.0;
    while ((root + 1.0) * (root + 1.0) <= static_cast<double>(accumulator_size)) {
        root += 1.0;
    }
    // The output (skip row 15 and fc2) is scaled so |y| is mostly below 1,
    // like a trained network's, and searches with it look ordinary.
    const auto fc0_range = std::max(2, static_cast<int>(300.0 / root));
    const auto weight = [&](int range) {
        return static_cast<std::int8_t>(random.next() % 256U == 0U
                                            ? (random.next() % 2U ? 127 : -127)
                                            : random.range(-range, range));
    };
    network.stacks.resize(output_buckets);
    for (auto& stack : network.stacks) {
        stack.fc0_weight.assign(kFc0Outputs * network.padded_inputs, 0);
        for (std::size_t row = 0; row < kFc0Outputs; ++row) {
            const bool skip = row == kFc0Outputs - 1U;
            for (std::size_t c = 0; c < accumulator_size; ++c) {
                stack.fc0_weight[row * network.padded_inputs + c] =
                    skip ? static_cast<std::int8_t>(random.range(
                               -std::max(1, fc0_range / 4),
                               std::max(1, fc0_range / 4)))
                         : weight(fc0_range);
            }
            stack.fc0_bias[row] =
                skip ? random.range(-500, 500) : random.range(-3000, 4000);
        }
        for (std::size_t row = 0; row < kFc1Outputs; ++row) {
            for (std::size_t c = 0; c < kFc1Inputs; ++c) {
                stack.fc1_weight[row * kFc1PaddedInputs + c] = weight(24);
            }
            stack.fc1_bias[row] = random.range(-2000, 3000);
        }
        for (auto& value : stack.fc2_weight) {
            value = weight(12);
        }
        stack.fc2_bias = random.range(-1000, 1000);
    }
    return network;
}

}  // namespace nnue::v3
