#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <vector>

#include "chess/position.hpp"
#include "chess/types.hpp"

// NNUE weight format v3 (docs/nnue-v3-format.md): HalfKAv2_hm features, an
// int16 accumulator, the pairwise clipped-ReLU product, and an integer int8
// dense stack per output bucket. Everything here is exact integer arithmetic
// (spec section 5), so the SIMD kernels (nnue/simd.hpp) and the scalar
// reference give the same `out` bit for bit, and so does the Python
// reference (training/nnue/v3_reference.py).
namespace nnue::v3 {

inline constexpr std::uint16_t kVersion = 3;
inline constexpr std::uint32_t kFeatureLayoutId = 2;

inline constexpr std::size_t kKingBuckets = 32;
inline constexpr std::size_t kPlanes = 11;
inline constexpr std::size_t kKingPlane = 10;
inline constexpr std::size_t kFeaturesPerBucket = kPlanes * 64U;  // 704
inline constexpr std::size_t kFeatureCount =
    kKingBuckets * kFeaturesPerBucket;  // 22528
// Legal positions have at most 32 pieces, so one perspective has at most 32
// active features; the export bound of spec section 3 covers exactly that.
inline constexpr std::size_t kMaxActiveFeatures = 32;

inline constexpr std::size_t kMinAccumulatorSize = 16;
inline constexpr std::size_t kMaxAccumulatorSize = 1024;
inline constexpr std::size_t kMaxOutputBuckets = 8;
inline constexpr std::size_t kFc0Outputs = 16;
inline constexpr std::size_t kFc1Inputs = 30;
inline constexpr std::size_t kFc1Outputs = 32;
// Dense inputs are zero-padded to a multiple of this (the SIMD block); the
// padding weights are zero, so padded sums equal the unpadded ones.
inline constexpr std::size_t kInputBlock = 32;
inline constexpr std::size_t kFc1PaddedInputs = 32;
// 127 * 64: one unit of `out` is y = 1 / 8128.
inline constexpr std::int32_t kOutputUnit = 8128;
inline constexpr float kTransformerScale = 127.0F;
inline constexpr float kDenseScale = 64.0F;
// Loader bound on every dense bias magnitude, so no int32 sum can overflow
// (the largest product sum is 1024 * 127 * 127 < 2^24).
inline constexpr std::int32_t kMaxDenseBias = 1 << 28;

constexpr std::size_t padded_inputs(std::size_t accumulator_size) noexcept {
    return (accumulator_size + kInputBlock - 1U) / kInputBlock * kInputBlock;
}

// A perspective's frame for its own king square: the king bucket (0..31)
// and the horizontal mirror (0 or 7) applied after the vertical
// orientation (spec section 2, steps 1-5).
struct KingFrame {
    std::uint32_t bucket = 0;
    std::uint8_t flip = 0;
};

constexpr chess::Square orient(chess::Color perspective,
                               chess::Square square) noexcept {
    return perspective == chess::Color::White
               ? square
               : static_cast<chess::Square>(square ^ 56U);
}

constexpr KingFrame king_frame(chess::Color perspective,
                               chess::Square king) noexcept {
    const auto k = orient(perspective, king);
    const auto flip = static_cast<std::uint8_t>((k & 7U) >= 4U ? 7U : 0U);
    const auto mirrored = static_cast<std::uint32_t>(k ^ flip);
    return {(mirrored >> 3U) * 4U + (mirrored & 7U), flip};
}

// Plane of a piece for `perspective`: own P..Q 0..4, their P..Q 5..9, either
// king 10.
constexpr std::size_t plane(chess::Color perspective,
                            chess::Piece piece) noexcept {
    const auto type = chess::piece_type(piece);
    if (type == chess::PieceType::King) {
        return kKingPlane;
    }
    return static_cast<std::size_t>(type) - 1U +
           (chess::piece_color(piece) == perspective ? 0U : 5U);
}

constexpr std::uint32_t feature_index(KingFrame frame,
                                      chess::Color perspective,
                                      chess::Piece piece,
                                      chess::Square square) noexcept {
    return static_cast<std::uint32_t>(
        frame.bucket * kFeaturesPerBucket + plane(perspective, piece) * 64U +
        static_cast<std::size_t>(orient(perspective, square) ^ frame.flip));
}

// Quantized v3 network (spec section 4), with dense weights zero-padded to
// the SIMD input block. Immutable once built; shared read-only by copies.
struct Network {
    struct Stack {
        std::array<std::int32_t, kFc0Outputs> fc0_bias{};
        // [16][padded_inputs]; input order is the stack input x.
        std::vector<std::int8_t> fc0_weight;
        std::array<std::int32_t, kFc1Outputs> fc1_bias{};
        // [32][32]; columns 30 and 31 are zero.
        std::array<std::int8_t, kFc1Outputs * kFc1PaddedInputs> fc1_weight{};
        std::int32_t fc2_bias = 0;
        std::array<std::int8_t, kFc1Outputs> fc2_weight{};
    };

    std::size_t accumulator_size = 0;
    std::size_t padded_inputs = 0;
    std::size_t output_buckets = 1;
    float output_scale = 1.0F;
    std::vector<std::int16_t> ft_bias;
    // [kFeatureCount][accumulator_size], feature-major.
    std::vector<std::int16_t> ft_weight;
    std::vector<Stack> stacks;

    const std::int16_t* row(std::uint32_t feature) const noexcept {
        return ft_weight.data() +
               static_cast<std::size_t>(feature) * accumulator_size;
    }
};

// Checks the dimensions and value ranges the integer path relies on: L even
// in [16, 1024], 1..8 buckets, int8 dense weights in [-127, 127], dense
// biases within kMaxDenseBias, and, for every accumulator channel j,
// |ft_bias[j]| + (sum of the 32 largest |ft_weight[f][j]|) <= 32767, so the
// int16 accumulator of any position with at most 32 pieces cannot overflow.
// Throws std::invalid_argument with the first violation.
void validate(const Network& network);

// out[c] = in[c] - sum(subs[i][c]) + sum(adds[j][c]) over int16 channels,
// wrapping (exact whenever the true result fits int16, which validate()
// guarantees for real accumulators). `out` may equal `in`. The dispatching
// version uses the SIMD kernel when one is compiled in.
void update_rows(std::int16_t* out, const std::int16_t* in,
                 const std::int16_t* const* subs, std::size_t sub_count,
                 const std::int16_t* const* adds, std::size_t add_count,
                 std::size_t size) noexcept;
void update_rows_scalar(std::int16_t* out, const std::int16_t* in,
                        const std::int16_t* const* subs, std::size_t sub_count,
                        const std::int16_t* const* adds, std::size_t add_count,
                        std::size_t size) noexcept;

// bias + active rows of one perspective, computed from scratch. Throws
// std::invalid_argument for a missing king or more than 32 pieces.
void refresh(const Network& network, const chess::Position& position,
             chess::Color perspective, std::int16_t* out);

// Spec section 5 from the two accumulators (side to move first): returns
// the integer `out`. forward() uses the SIMD kernels when compiled in;
// forward_scalar() is the plain reference. They are bit-identical.
std::int32_t forward(const Network& network, const std::int16_t* stm,
                     const std::int16_t* nstm, std::size_t bucket) noexcept;
std::int32_t forward_scalar(const Network& network, const std::int16_t* stm,
                            const std::int16_t* nstm,
                            std::size_t bucket) noexcept;

// runtime = (out / 8128.0f) * output_scale, in float.
float runtime_units(const Network& network, std::int32_t out) noexcept;

// Fresh refresh of both perspectives plus forward(): the integer `out`.
std::int32_t evaluate_out(const Network& network,
                          const chess::Position& position);

// Random valid network (deterministic in `seed`): transformer values within
// the overflow bound, dense values spread so every activation range occurs.
Network random_network(std::uint64_t seed, std::size_t accumulator_size,
                       std::size_t output_buckets);

}  // namespace nnue::v3
