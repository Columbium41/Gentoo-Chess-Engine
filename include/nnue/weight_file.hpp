#pragma once

#include <array>
#include <cstdint>
#include <filesystem>

#include "nnue/nnue.hpp"

namespace nnue {

inline constexpr std::array<std::uint8_t, 8> kWeightFileMagic{
    'C', 'H', 'N', 'N', 'U', 'E', '0', '1'};
inline constexpr std::uint16_t kWeightFileVersion = 1;
// v2 adds output buckets (material layer stacks); see below.
inline constexpr std::uint16_t kWeightFileBucketedVersion = 2;
inline constexpr std::uint16_t kWeightFileHeaderSize = 64;
inline constexpr std::uint32_t kHalfKpFeatureLayoutId = 1;

// The fixed header is little-endian. The payload stores signed int16 values
// in white/black bias, white/black transformer, linear1, linear1 bias,
// linear2, linear2 bias, output, and output bias order. Python exporters must
// preserve this v1 contract; provenance and score-unit metadata live beside
// the binary file.
//
// v2 (output buckets) keeps the v1 header layout except that the version is 2
// and the u16 at byte offset 26 (reserved and zero in v1) holds the bucket
// count, 2 to kMaxOutputBuckets. The payload order is the same; each dense
// tensor (linear1 through output) holds one copy per bucket, bucket-major,
// and the output bias is one value per bucket. A single-bucket network is
// always written as v1, so v1 files are unchanged.
struct QuantizationScales {
    float transformer = 1.0F;
    float dense = 1.0F;
};

struct WeightFileMetadata {
    std::uint16_t version = 0;
    std::uint16_t header_size = 0;
    std::uint32_t feature_layout_id = 0;
    std::size_t feature_count = 0;
    std::size_t accumulator_size = 0;
    std::size_t hidden_size = 0;
    // 1 for v1 files.
    std::size_t output_buckets = 1;
    std::uint8_t transformer_bits = 0;
    std::uint8_t dense_bits = 0;
    QuantizationScales scales;
    float output_scale = 0.0F;
    std::uint64_t payload_size = 0;
    std::uint32_t payload_checksum = 0;
};

class WeightFile {
public:
    static WeightFileMetadata inspect(const std::filesystem::path& path);
    static NetworkParameters load(const std::filesystem::path& path);
    static NnueNetwork load_network(const std::filesystem::path& path);
    static void save(const std::filesystem::path& path,
                     const NetworkParameters& parameters,
                     QuantizationScales scales = {});
};

}  // namespace nnue
