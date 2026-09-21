#pragma once

#include <array>
#include <cstdint>
#include <filesystem>

#include "nnue/nnue.hpp"

namespace nnue {

inline constexpr std::array<std::uint8_t, 8> kWeightFileMagic{
    'C', 'H', 'N', 'N', 'U', 'E', '0', '1'};
inline constexpr std::uint16_t kWeightFileVersion = 1;
inline constexpr std::uint16_t kWeightFileHeaderSize = 64;
inline constexpr std::uint32_t kHalfKpFeatureLayoutId = 1;

// The fixed header is little-endian. The payload stores signed int16 values
// in white/black bias, white/black transformer, linear1, linear1 bias,
// linear2, linear2 bias, output, and output bias order.
struct QuantizationScales {
    float transformer = 1.0F;
    float dense = 1.0F;
};

class WeightFile {
public:
    static NetworkParameters load(const std::filesystem::path& path);
    static NnueNetwork load_network(const std::filesystem::path& path);
    static void save(const std::filesystem::path& path,
                     const NetworkParameters& parameters,
                     QuantizationScales scales = {});
};

}  // namespace nnue
