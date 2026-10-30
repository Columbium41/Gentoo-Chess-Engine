#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string_view>

// Explicit SIMD kernels for integer NNUE inference (IntegerNetwork networks).
// Selected at compile time: NEON on AArch64 (__ARM_NEON and __aarch64__),
// else AVX2 when __AVX2__ is defined (x86-64 builds need -mavx2 or
// -march=x86-64-v3 or newer), else none.
// CHESS_NNUE_SIMD=0 (CMake -DCHESS_NNUE_SIMD=OFF) forces the scalar path.
//
// Every kernel computes exact integer results (int32 accumulator sums, or
// first-layer sums mod 2^32), so any evaluation order gives the same values
// as the scalar path: integer addition is associative, and wrapping vector
// adds are exact mod 2^32. Results are therefore bit-identical to the scalar
// build; only the float layers after the first one round, and they are the
// same scalar code in both builds (tests/nnue/nnue_simd_test.cpp checks).
// The v1/v2 accumulator stays int32: the README's October 23 note explains
// why int16 storage is not provably safe for those networks. Weight format
// v3 (nnue/v3.hpp) uses int16, which its loader proves safe; its kernels
// are at the end of this file.
#ifndef CHESS_NNUE_SIMD
#define CHESS_NNUE_SIMD 1
#endif

#if CHESS_NNUE_SIMD && defined(__ARM_NEON) && defined(__aarch64__)
#define CHESS_NNUE_SIMD_NEON 1
#define CHESS_NNUE_SIMD_KERNELS 1
#include <arm_neon.h>
#elif CHESS_NNUE_SIMD && defined(__AVX2__)
#define CHESS_NNUE_SIMD_AVX2 1
#define CHESS_NNUE_SIMD_KERNELS 1
#include <immintrin.h>
#else
#define CHESS_NNUE_SIMD_KERNELS 0
#endif

namespace nnue {

namespace detail {

// Inputs per nonzero mask when the first layer collects its active inputs.
inline constexpr std::size_t kMaskBlock = 8;

// For every 8-bit mask, the positions of its set bits in increasing order
// (unused entries zero) and their count.
struct ActiveTable {
    std::array<std::array<std::uint16_t, kMaskBlock>, 256> positions{};
    std::array<std::uint8_t, 256> counts{};
};

constexpr ActiveTable make_active_table() noexcept {
    ActiveTable table;
    for (std::size_t mask = 0; mask < 256U; ++mask) {
        std::size_t count = 0;
        for (std::size_t bit = 0; bit < kMaskBlock; ++bit) {
            if ((mask >> bit) & 1U) {
                table.positions[mask][count++] =
                    static_cast<std::uint16_t>(bit);
            }
        }
        table.counts[mask] = static_cast<std::uint8_t>(count);
    }
    return table;
}

inline constexpr ActiveTable kActiveTable = make_active_table();

// For every 8-bit mask, the byte shuffle (NEON tbl / SSSE3 pshufb indices)
// that moves the int16 lanes of its set bits, in increasing order, to the
// front of a vector: lane p is bytes 2p and 2p + 1.
struct ShuffleTable {
    std::array<std::array<std::uint8_t, 2U * kMaskBlock>, 256> bytes{};
};

constexpr ShuffleTable make_shuffle_table() noexcept {
    ShuffleTable table;
    for (std::size_t mask = 0; mask < 256U; ++mask) {
        for (std::size_t lane = 0; lane < kMaskBlock; ++lane) {
            const auto position = kActiveTable.positions[mask][lane];
            table.bytes[mask][2U * lane] =
                static_cast<std::uint8_t>(2U * position);
            table.bytes[mask][2U * lane + 1U] =
                static_cast<std::uint8_t>(2U * position + 1U);
        }
    }
    return table;
}

inline constexpr ShuffleTable kShuffleTable = make_shuffle_table();

}  // namespace detail

namespace simd {

inline constexpr bool kEnabled = CHESS_NNUE_SIMD_KERNELS != 0;

#if defined(CHESS_NNUE_SIMD_NEON)
inline constexpr std::string_view kName = "neon";
#elif defined(CHESS_NNUE_SIMD_AVX2)
inline constexpr std::string_view kName = "avx2";
#else
inline constexpr std::string_view kName = "scalar";
#endif

// First-layer hidden rows per weight column (IntegerNetwork::kColumn).
inline constexpr std::size_t kColumnRows = 32;

#if CHESS_NNUE_SIMD_KERNELS

// Channels kept in registers per pass of update_rows.
inline constexpr std::size_t kUpdateBlock = 64;

// out[c] = in[c] - sum(subs[i][c]) + sum(adds[j][c]) for c < size, in one
// pass over the channels (blocks of kUpdateBlock held in registers while
// every row is applied). `out` may equal `in`; rows must not overlap `out`.
inline void update_rows(std::int32_t* out, const std::int32_t* in,
                        const std::int16_t* const* subs, std::size_t sub_count,
                        const std::int16_t* const* adds, std::size_t add_count,
                        std::size_t size) noexcept {
    std::size_t channel = 0;
#if defined(CHESS_NNUE_SIMD_NEON)
    for (; channel + kUpdateBlock <= size; channel += kUpdateBlock) {
        int32x4_t acc[16];
        for (std::size_t k = 0; k < 16U; ++k) {
            acc[k] = vld1q_s32(in + channel + 4U * k);
        }
        for (std::size_t row = 0; row < sub_count; ++row) {
            const std::int16_t* weights = subs[row] + channel;
            for (std::size_t k = 0; k < 8U; ++k) {
                const int16x8_t w = vld1q_s16(weights + 8U * k);
                acc[2U * k] = vsubw_s16(acc[2U * k], vget_low_s16(w));
                acc[2U * k + 1U] = vsubw_high_s16(acc[2U * k + 1U], w);
            }
        }
        for (std::size_t row = 0; row < add_count; ++row) {
            const std::int16_t* weights = adds[row] + channel;
            for (std::size_t k = 0; k < 8U; ++k) {
                const int16x8_t w = vld1q_s16(weights + 8U * k);
                acc[2U * k] = vaddw_s16(acc[2U * k], vget_low_s16(w));
                acc[2U * k + 1U] = vaddw_high_s16(acc[2U * k + 1U], w);
            }
        }
        for (std::size_t k = 0; k < 16U; ++k) {
            vst1q_s32(out + channel + 4U * k, acc[k]);
        }
    }
    for (; channel + 8U <= size; channel += 8U) {
        int32x4_t low = vld1q_s32(in + channel);
        int32x4_t high = vld1q_s32(in + channel + 4U);
        for (std::size_t row = 0; row < sub_count; ++row) {
            const int16x8_t w = vld1q_s16(subs[row] + channel);
            low = vsubw_s16(low, vget_low_s16(w));
            high = vsubw_high_s16(high, w);
        }
        for (std::size_t row = 0; row < add_count; ++row) {
            const int16x8_t w = vld1q_s16(adds[row] + channel);
            low = vaddw_s16(low, vget_low_s16(w));
            high = vaddw_high_s16(high, w);
        }
        vst1q_s32(out + channel, low);
        vst1q_s32(out + channel + 4U, high);
    }
#else
    for (; channel + kUpdateBlock <= size; channel += kUpdateBlock) {
        __m256i acc[8];
        for (std::size_t k = 0; k < 8U; ++k) {
            acc[k] = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(in + channel + 8U * k));
        }
        for (std::size_t row = 0; row < sub_count; ++row) {
            const std::int16_t* weights = subs[row] + channel;
            for (std::size_t k = 0; k < 8U; ++k) {
                const __m256i w = _mm256_cvtepi16_epi32(_mm_loadu_si128(
                    reinterpret_cast<const __m128i*>(weights + 8U * k)));
                acc[k] = _mm256_sub_epi32(acc[k], w);
            }
        }
        for (std::size_t row = 0; row < add_count; ++row) {
            const std::int16_t* weights = adds[row] + channel;
            for (std::size_t k = 0; k < 8U; ++k) {
                const __m256i w = _mm256_cvtepi16_epi32(_mm_loadu_si128(
                    reinterpret_cast<const __m128i*>(weights + 8U * k)));
                acc[k] = _mm256_add_epi32(acc[k], w);
            }
        }
        for (std::size_t k = 0; k < 8U; ++k) {
            _mm256_storeu_si256(
                reinterpret_cast<__m256i*>(out + channel + 8U * k), acc[k]);
        }
    }
    for (; channel + 8U <= size; channel += 8U) {
        __m256i acc = _mm256_loadu_si256(
            reinterpret_cast<const __m256i*>(in + channel));
        for (std::size_t row = 0; row < sub_count; ++row) {
            acc = _mm256_sub_epi32(
                acc, _mm256_cvtepi16_epi32(_mm_loadu_si128(
                         reinterpret_cast<const __m128i*>(subs[row] +
                                                          channel))));
        }
        for (std::size_t row = 0; row < add_count; ++row) {
            acc = _mm256_add_epi32(
                acc, _mm256_cvtepi16_epi32(_mm_loadu_si128(
                         reinterpret_cast<const __m128i*>(adds[row] +
                                                          channel))));
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + channel), acc);
    }
#endif
    for (; channel < size; ++channel) {
        std::int32_t value = in[channel];
        for (std::size_t row = 0; row < sub_count; ++row) {
            value -= subs[row][channel];
        }
        for (std::size_t row = 0; row < add_count; ++row) {
            value += adds[row][channel];
        }
        out[channel] = value;
    }
}

// clamp(values, 0, limit) (limit in [1, 32767]) for `size` accumulator
// values, appending each nonzero result's index (plus `offset`) to `active`
// and its value to `active_values`, in increasing index order; returns the
// new count. Both arrays need kMaskBlock entries of slack past the final
// count. The same inputs, in the same order, as the scalar clamp_inputs.
inline std::size_t clamp_inputs(const std::int32_t* values, std::size_t size,
                                std::int16_t limit, std::size_t offset,
                                std::uint16_t* active,
                                std::int16_t* active_values,
                                std::size_t count) noexcept {
    constexpr auto kBlock = detail::kMaskBlock;
    const auto& table = detail::kActiveTable;
    std::size_t index = 0;
#if defined(CHESS_NNUE_SIMD_NEON)
    // Saturating narrow then clamp in int16 equals the int32 clamp, since
    // 0 <= limit <= 32767 and saturation keeps the order.
    const int16x8_t zero = vdupq_n_s16(0);
    const int16x8_t high = vdupq_n_s16(limit);
    const auto clamp8 = [&](std::size_t at) {
        return vminq_s16(
            vmaxq_s16(vcombine_s16(vqmovn_s32(vld1q_s32(values + at)),
                                   vqmovn_s32(vld1q_s32(values + at + 4U))),
                      zero),
            high);
    };
    // Appends block `at`'s nonzero lanes: indices from the position table,
    // values compacted by the byte shuffle.
    const auto emit = [&](int16x8_t clamped, std::size_t mask,
                          std::size_t at) {
        vst1q_u16(active + count,
                  vaddq_u16(vld1q_u16(table.positions[mask].data()),
                            vdupq_n_u16(static_cast<std::uint16_t>(
                                offset + at))));
        vst1q_s16(active_values + count,
                  vreinterpretq_s16_u8(vqtbl1q_u8(
                      vreinterpretq_u8_s16(clamped),
                      vld1q_u8(detail::kShuffleTable.bytes[mask].data()))));
        count += table.counts[mask];
    };
    constexpr std::array<std::uint8_t, 2U * kBlock> kByteBits{
        1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
    const uint8x16_t byte_bits = vld1q_u8(kByteBits.data());
    // 64 inputs at a time: the eight block masks are formed together by
    // pairwise adds and moved to a general register once.
    for (; index + 8U * kBlock <= size; index += 8U * kBlock) {
        int16x8_t clamped[8];
        for (std::size_t block = 0; block < 8U; ++block) {
            clamped[block] = clamp8(index + kBlock * block);
        }
        uint8x16_t nonzero[4];
        for (std::size_t pair = 0; pair < 4U; ++pair) {
            nonzero[pair] = vandq_u8(
                vcombine_u8(
                    vmovn_u16(vtstq_s16(clamped[2U * pair],
                                        clamped[2U * pair])),
                    vmovn_u16(vtstq_s16(clamped[2U * pair + 1U],
                                        clamped[2U * pair + 1U]))),
                byte_bits);
        }
        const uint8x16_t quads =
            vpaddq_u8(vpaddq_u8(nonzero[0], nonzero[1]),
                      vpaddq_u8(nonzero[2], nonzero[3]));
        const std::uint64_t masks =
            vgetq_lane_u64(vreinterpretq_u64_u8(vpaddq_u8(quads, quads)), 0);
        for (std::size_t block = 0; block < 8U; ++block) {
            emit(clamped[block],
                 static_cast<std::size_t>((masks >> (8U * block)) & 0xFFU),
                 index + kBlock * block);
        }
    }
    constexpr std::array<std::uint16_t, kBlock> kBits{1, 2, 4, 8,
                                                      16, 32, 64, 128};
    const uint16x8_t bits = vld1q_u16(kBits.data());
    for (; index + kBlock <= size; index += kBlock) {
        const int16x8_t clamped = clamp8(index);
        emit(clamped,
             static_cast<std::size_t>(vaddvq_u16(
                 vandq_u16(vtstq_s16(clamped, clamped), bits))),
             index);
    }
#else
    const __m128i zero = _mm_setzero_si128();
    const __m128i high = _mm_set1_epi16(limit);
    for (; index + kBlock <= size; index += kBlock) {
        // _mm_packs_epi32 saturates to int16 in element order.
        const __m128i narrow = _mm_packs_epi32(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(values + index)),
            _mm_loadu_si128(
                reinterpret_cast<const __m128i*>(values + index + 4U)));
        const __m128i clamped =
            _mm_min_epi16(_mm_max_epi16(narrow, zero), high);
        const auto mask = static_cast<std::size_t>(
            _mm_movemask_epi8(_mm_packs_epi16(
                _mm_cmpgt_epi16(clamped, zero), zero)) &
            0xFF);
        const __m128i positions = _mm_loadu_si128(
            reinterpret_cast<const __m128i*>(table.positions[mask].data()));
        _mm_storeu_si128(
            reinterpret_cast<__m128i*>(active + count),
            _mm_add_epi16(positions, _mm_set1_epi16(static_cast<std::int16_t>(
                                         offset + index))));
        _mm_storeu_si128(
            reinterpret_cast<__m128i*>(active_values + count),
            _mm_shuffle_epi8(clamped,
                             _mm_loadu_si128(reinterpret_cast<const __m128i*>(
                                 detail::kShuffleTable.bytes[mask].data()))));
        count += table.counts[mask];
    }
#endif
    for (; index < size; ++index) {
        const std::int32_t value = values[index];
        const std::int32_t clamped =
            value < 0 ? 0 : (value > limit ? limit : value);
        active[count] = static_cast<std::uint16_t>(offset + index);
        active_values[count] = static_cast<std::int16_t>(clamped);
        count += clamped != 0 ? 1U : 0U;
    }
    return count;
}

#if defined(CHESS_NNUE_SIMD_NEON)
namespace detail {

// acc += column * x[Lane] over the kColumnRows rows (8 int32x4 lanes).
template <int Lane>
inline void multiply_add_column(int32x4_t* acc, const std::int16_t* column,
                                int16x8_t x) noexcept {
    for (std::size_t k = 0; k < 4U; ++k) {
        const int16x8_t w = vld1q_s16(column + 8U * k);
        acc[2U * k] = vmlal_laneq_s16(acc[2U * k], vget_low_s16(w), x, Lane);
        acc[2U * k + 1U] = vmlal_high_laneq_s16(acc[2U * k + 1U], w, x, Lane);
    }
}

}  // namespace detail
#endif

// out[r] = sum over items j < count of
// columns[active[j] * kColumnRows + r] * values[j], mod 2^32, for
// r < kColumnRows. Exact whenever the true sum fits int32 (wrapping adds
// are exact mod 2^32). Values must be in [0, 32767]; `values` needs
// kMaskBlock readable entries past `count` (clamp_inputs' slack).
inline void sparse_columns(const std::int16_t* columns,
                           const std::uint16_t* active,
                           const std::int16_t* values, std::size_t count,
                           std::uint32_t* out) noexcept {
    std::size_t item = 0;
#if defined(CHESS_NNUE_SIMD_NEON)
    // Two independent sets of 8 accumulators (alternate items), so each
    // multiply-add chain is half as long. Eight values load at once and
    // multiply by lane, with no per-item scalar load or broadcast.
    int32x4_t even[8];
    int32x4_t odd[8];
    for (std::size_t k = 0; k < 8U; ++k) {
        even[k] = vdupq_n_s32(0);
        odd[k] = vdupq_n_s32(0);
    }
    const auto column = [&](std::size_t offset) {
        return columns + static_cast<std::size_t>(active[item + offset]) *
                             kColumnRows;
    };
    for (; item + 8U <= count; item += 8U) {
        const int16x8_t x = vld1q_s16(values + item);
        detail::multiply_add_column<0>(even, column(0), x);
        detail::multiply_add_column<1>(odd, column(1), x);
        detail::multiply_add_column<2>(even, column(2), x);
        detail::multiply_add_column<3>(odd, column(3), x);
        detail::multiply_add_column<4>(even, column(4), x);
        detail::multiply_add_column<5>(odd, column(5), x);
        detail::multiply_add_column<6>(even, column(6), x);
        detail::multiply_add_column<7>(odd, column(7), x);
    }
    for (; item < count; ++item) {
        detail::multiply_add_column<0>(even, column(0),
                                       vld1q_dup_s16(values + item));
    }
    for (std::size_t k = 0; k < 8U; ++k) {
        vst1q_u32(out + 4U * k,
                  vreinterpretq_u32_s32(vaddq_s32(even[k], odd[k])));
    }
#else
    // _mm256_madd_epi16 on two interleaved columns: each int32 lane gets
    // w0[r] * x0 + w1[r] * x1 (no overflow: values are non-negative int16).
    // unpacklo/unpackhi interleave within 128-bit lanes, so accumulator
    // `low[h]` holds rows {0-3, 8-11} and `high[h]` rows {4-7, 12-15} of
    // the 16-row half h; the final permutes restore row order.
    __m256i low[2] = {_mm256_setzero_si256(), _mm256_setzero_si256()};
    __m256i high[2] = {_mm256_setzero_si256(), _mm256_setzero_si256()};
    __m256i low_odd[2] = {_mm256_setzero_si256(), _mm256_setzero_si256()};
    __m256i high_odd[2] = {_mm256_setzero_si256(), _mm256_setzero_si256()};
    // Values j and j + 1 as one int32 (value j in the low half).
    const auto pair_at = [&](std::size_t offset) {
        std::int32_t pair = 0;
        std::memcpy(&pair, values + item + offset, sizeof(pair));
        return _mm256_set1_epi32(pair);
    };
    const auto column = [&](std::size_t offset) {
        return columns + static_cast<std::size_t>(active[item + offset]) *
                             kColumnRows;
    };
    const auto accumulate = [](__m256i* lows, __m256i* highs,
                               const std::int16_t* column0,
                               const std::int16_t* column1, __m256i pair) {
        for (std::size_t h = 0; h < 2U; ++h) {
            const __m256i w0 = _mm256_loadu_si256(
                reinterpret_cast<const __m256i*>(column0 + 16U * h));
            const __m256i w1 =
                column1 == nullptr
                    ? _mm256_setzero_si256()
                    : _mm256_loadu_si256(reinterpret_cast<const __m256i*>(
                          column1 + 16U * h));
            lows[h] = _mm256_add_epi32(
                lows[h],
                _mm256_madd_epi16(_mm256_unpacklo_epi16(w0, w1), pair));
            highs[h] = _mm256_add_epi32(
                highs[h],
                _mm256_madd_epi16(_mm256_unpackhi_epi16(w0, w1), pair));
        }
    };
    for (; item + 4U <= count; item += 4U) {
        accumulate(low, high, column(0), column(1), pair_at(0));
        accumulate(low_odd, high_odd, column(2), column(3), pair_at(2));
    }
    if (item + 2U <= count) {
        accumulate(low, high, column(0), column(1), pair_at(0));
        item += 2U;
    }
    if (item < count) {
        // The second half of the pair multiplies a zero column.
        accumulate(low, high, column(0), nullptr, pair_at(0));
    }
    for (std::size_t h = 0; h < 2U; ++h) {
        const __m256i lows = _mm256_add_epi32(low[h], low_odd[h]);
        const __m256i highs = _mm256_add_epi32(high[h], high_odd[h]);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + 16U * h),
                            _mm256_permute2x128_si256(lows, highs, 0x20));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + 16U * h + 8U),
                            _mm256_permute2x128_si256(lows, highs, 0x31));
    }
#endif
}

// ---- v3 kernels (nnue/v3.hpp; docs/nnue-v3-format.md section 5) ----
//
// All exact integer arithmetic, bit-identical to the scalar reference in
// src/nnue/v3.cpp: int16 adds wrap exactly like the scalar int16 cast, the
// pairwise product is at most 127 * 127 (fits int16), and int8 x uint8 pair
// sums are at most 2 * 127 * 127 = 32258, so neither vpmaddubsw nor the
// NEON widening multiply-add ever saturates.

// Channels kept in registers per pass of update_rows_i16.
inline constexpr std::size_t kUpdateBlockI16 = 128;

// out[c] = in[c] - sum(subs[i][c]) + sum(adds[j][c]) over int16 channels,
// wrapping. `out` may equal `in`; rows must not overlap `out`.
inline void update_rows_i16(std::int16_t* out, const std::int16_t* in,
                            const std::int16_t* const* subs,
                            std::size_t sub_count,
                            const std::int16_t* const* adds,
                            std::size_t add_count, std::size_t size) noexcept {
    std::size_t channel = 0;
#if defined(CHESS_NNUE_SIMD_NEON)
    for (; channel + kUpdateBlockI16 <= size; channel += kUpdateBlockI16) {
        int16x8_t acc[16];
        for (std::size_t k = 0; k < 16U; ++k) {
            acc[k] = vld1q_s16(in + channel + 8U * k);
        }
        for (std::size_t row = 0; row < sub_count; ++row) {
            const std::int16_t* weights = subs[row] + channel;
            for (std::size_t k = 0; k < 16U; ++k) {
                acc[k] = vsubq_s16(acc[k], vld1q_s16(weights + 8U * k));
            }
        }
        for (std::size_t row = 0; row < add_count; ++row) {
            const std::int16_t* weights = adds[row] + channel;
            for (std::size_t k = 0; k < 16U; ++k) {
                acc[k] = vaddq_s16(acc[k], vld1q_s16(weights + 8U * k));
            }
        }
        for (std::size_t k = 0; k < 16U; ++k) {
            vst1q_s16(out + channel + 8U * k, acc[k]);
        }
    }
    for (; channel + 8U <= size; channel += 8U) {
        int16x8_t acc = vld1q_s16(in + channel);
        for (std::size_t row = 0; row < sub_count; ++row) {
            acc = vsubq_s16(acc, vld1q_s16(subs[row] + channel));
        }
        for (std::size_t row = 0; row < add_count; ++row) {
            acc = vaddq_s16(acc, vld1q_s16(adds[row] + channel));
        }
        vst1q_s16(out + channel, acc);
    }
#else
    const auto load = [](const std::int16_t* at) {
        return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(at));
    };
    for (; channel + kUpdateBlockI16 <= size; channel += kUpdateBlockI16) {
        __m256i acc[8];
        for (std::size_t k = 0; k < 8U; ++k) {
            acc[k] = load(in + channel + 16U * k);
        }
        for (std::size_t row = 0; row < sub_count; ++row) {
            const std::int16_t* weights = subs[row] + channel;
            for (std::size_t k = 0; k < 8U; ++k) {
                acc[k] = _mm256_sub_epi16(acc[k], load(weights + 16U * k));
            }
        }
        for (std::size_t row = 0; row < add_count; ++row) {
            const std::int16_t* weights = adds[row] + channel;
            for (std::size_t k = 0; k < 8U; ++k) {
                acc[k] = _mm256_add_epi16(acc[k], load(weights + 16U * k));
            }
        }
        for (std::size_t k = 0; k < 8U; ++k) {
            _mm256_storeu_si256(
                reinterpret_cast<__m256i*>(out + channel + 16U * k), acc[k]);
        }
    }
    for (; channel + 16U <= size; channel += 16U) {
        __m256i acc = load(in + channel);
        for (std::size_t row = 0; row < sub_count; ++row) {
            acc = _mm256_sub_epi16(acc, load(subs[row] + channel));
        }
        for (std::size_t row = 0; row < add_count; ++row) {
            acc = _mm256_add_epi16(acc, load(adds[row] + channel));
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + channel), acc);
    }
#endif
    for (; channel < size; ++channel) {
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

// out[i] = (clamp(acc[i], 0, 127) * clamp(acc[i + half], 0, 127)) >> 7 for
// i < half (values 0..126).
inline void pairwise_u8(const std::int16_t* acc, std::size_t half,
                        std::uint8_t* out) noexcept {
    std::size_t index = 0;
#if defined(CHESS_NNUE_SIMD_NEON)
    const int16x8_t zero = vdupq_n_s16(0);
    const int16x8_t top = vdupq_n_s16(127);
    const auto clamp = [&](const std::int16_t* at) {
        return vminq_s16(vmaxq_s16(vld1q_s16(at), zero), top);
    };
    const auto product = [&](std::size_t at) {
        return vmovn_u16(vshrq_n_u16(
            vreinterpretq_u16_s16(
                vmulq_s16(clamp(acc + at), clamp(acc + half + at))),
            7));
    };
    for (; index + 16U <= half; index += 16U) {
        vst1q_u8(out + index,
                 vcombine_u8(product(index), product(index + 8U)));
    }
    for (; index + 8U <= half; index += 8U) {
        vst1_u8(out + index, product(index));
    }
#else
    const __m256i zero = _mm256_setzero_si256();
    const __m256i top = _mm256_set1_epi16(127);
    const auto product = [&](std::size_t at) {
        const auto clamp = [&](const std::int16_t* from) {
            return _mm256_min_epi16(
                _mm256_max_epi16(
                    _mm256_loadu_si256(reinterpret_cast<const __m256i*>(from)),
                    zero),
                top);
        };
        return _mm256_srli_epi16(
            _mm256_mullo_epi16(clamp(acc + at), clamp(acc + half + at)), 7);
    };
    for (; index + 32U <= half; index += 32U) {
        // packus interleaves 128-bit lanes; the permute restores order.
        const __m256i packed = _mm256_permute4x64_epi64(
            _mm256_packus_epi16(product(index), product(index + 16U)), 0xD8);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + index), packed);
    }
    for (; index + 16U <= half; index += 16U) {
        const __m256i p = product(index);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out + index),
                         _mm_packus_epi16(_mm256_castsi256_si128(p),
                                          _mm256_extracti128_si256(p, 1)));
    }
#endif
    for (; index < half; ++index) {
        const int a = std::min(std::max(static_cast<int>(acc[index]), 0), 127);
        const int b =
            std::min(std::max(static_cast<int>(acc[index + half]), 0), 127);
        out[index] = static_cast<std::uint8_t>((a * b) >> 7);
    }
}

#if defined(CHESS_NNUE_SIMD_NEON)
namespace detail {

// acc += pairwise sums of int8 w times int8 x (x in [0, 127]).
inline int32x4_t dot_i8(int32x4_t acc, int8x16_t w, int8x16_t x) noexcept {
#if defined(__ARM_FEATURE_DOTPROD)
    return vdotq_s32(acc, w, x);
#else
    int16x8_t products = vmull_s8(vget_low_s8(w), vget_low_s8(x));
    products = vmlal_high_s8(products, w, x);
    return vpadalq_s16(acc, products);
#endif
}

}  // namespace detail
#endif

// out[r] = bias[r] + sum over c < cols of weights[r * cols + c] * x[c], for
// r < rows. cols is a multiple of 32, x in [0, 127], weights in
// [-127, 127]; exact int32 (the v3 loader bounds the biases).
inline void affine_i8u8(const std::int8_t* weights, const std::int32_t* bias,
                        const std::uint8_t* x, std::size_t rows,
                        std::size_t cols, std::int32_t* out) noexcept {
    std::size_t row = 0;
#if defined(CHESS_NNUE_SIMD_NEON)
    for (; row + 4U <= rows; row += 4U) {
        int32x4_t acc[4] = {vdupq_n_s32(0), vdupq_n_s32(0), vdupq_n_s32(0),
                            vdupq_n_s32(0)};
        for (std::size_t c = 0; c < cols; c += 16U) {
            const int8x16_t input = vreinterpretq_s8_u8(vld1q_u8(x + c));
            for (std::size_t k = 0; k < 4U; ++k) {
                acc[k] = detail::dot_i8(
                    acc[k], vld1q_s8(weights + (row + k) * cols + c), input);
            }
        }
        for (std::size_t k = 0; k < 4U; ++k) {
            out[row + k] = bias[row + k] + vaddvq_s32(acc[k]);
        }
    }
    for (; row < rows; ++row) {
        int32x4_t acc = vdupq_n_s32(0);
        for (std::size_t c = 0; c < cols; c += 16U) {
            acc = detail::dot_i8(acc, vld1q_s8(weights + row * cols + c),
                                 vreinterpretq_s8_u8(vld1q_u8(x + c)));
        }
        out[row] = bias[row] + vaddvq_s32(acc);
    }
#else
    const __m256i ones = _mm256_set1_epi16(1);
    const auto load = [](const void* at) {
        return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(at));
    };
    const auto horizontal = [](__m256i value) {
        __m128i sum = _mm_add_epi32(_mm256_castsi256_si128(value),
                                    _mm256_extracti128_si256(value, 1));
        sum = _mm_hadd_epi32(sum, sum);
        sum = _mm_hadd_epi32(sum, sum);
        return _mm_cvtsi128_si32(sum);
    };
    for (; row + 4U <= rows; row += 4U) {
        __m256i acc[4] = {_mm256_setzero_si256(), _mm256_setzero_si256(),
                          _mm256_setzero_si256(), _mm256_setzero_si256()};
        for (std::size_t c = 0; c < cols; c += 32U) {
            const __m256i input = load(x + c);
            for (std::size_t k = 0; k < 4U; ++k) {
                acc[k] = _mm256_add_epi32(
                    acc[k],
                    _mm256_madd_epi16(
                        _mm256_maddubs_epi16(
                            input, load(weights + (row + k) * cols + c)),
                        ones));
            }
        }
        for (std::size_t k = 0; k < 4U; ++k) {
            out[row + k] = bias[row + k] + horizontal(acc[k]);
        }
    }
    for (; row < rows; ++row) {
        __m256i acc = _mm256_setzero_si256();
        for (std::size_t c = 0; c < cols; c += 32U) {
            acc = _mm256_add_epi32(
                acc, _mm256_madd_epi16(
                         _mm256_maddubs_epi16(load(x + c),
                                              load(weights + row * cols + c)),
                         ones));
        }
        out[row] = bias[row] + horizontal(acc);
    }
#endif
}

#endif  // CHESS_NNUE_SIMD_KERNELS

}  // namespace simd

}  // namespace nnue
