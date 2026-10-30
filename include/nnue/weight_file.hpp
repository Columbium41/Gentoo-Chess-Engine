#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>

#include "nnue/nnue.hpp"
#include "nnue/v3.hpp"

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
//
// v3 (version 3, feature layout 2: HalfKAv2_hm, pairwise activation, int8
// dense stack) is specified in docs/nnue-v3-format.md. Its header has the
// same offsets (dense bits 8, bucket count 1 to 8 at offset 26, scales 127
// and 64, reserved bytes zero); its payload is the int16 transformer
// followed by each bucket's int32/int8 stack. inspect() accepts it,
// load_network() returns a v3 NnueNetwork, and load() (float parameters)
// rejects it.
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
    // v3 files: strict load (header, exact payload size, checksum, and
    // v3::validate) and save.
    static std::shared_ptr<const v3::Network> load_v3(
        const std::filesystem::path& path);
    static void save_v3(const std::filesystem::path& path,
                        const v3::Network& network);
};

}  // namespace nnue
