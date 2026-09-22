#include "nnue/weight_file.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace nnue {

namespace {

[[noreturn]] void malformed(const std::filesystem::path& path,
                            const std::string& detail) {
    throw std::runtime_error("invalid NNUE weight file '" + path.string() +
                             "': " + detail);
}

std::uint32_t crc32(std::span<const std::uint8_t> bytes) noexcept {
    std::uint32_t crc = 0xffffffffU;
    for (const auto byte : bytes) {
        crc ^= byte;
        for (int bit = 0; bit < 8; ++bit) {
            crc = (crc >> 1) ^ (0xedb88320U & (0U - (crc & 1U)));
        }
    }
    return ~crc;
}

void append_u16(std::vector<std::uint8_t>& bytes, std::uint16_t value) {
    bytes.push_back(static_cast<std::uint8_t>(value));
    bytes.push_back(static_cast<std::uint8_t>(value >> 8));
}

void append_u32(std::vector<std::uint8_t>& bytes, std::uint32_t value) {
    for (int shift = 0; shift < 32; shift += 8) {
        bytes.push_back(static_cast<std::uint8_t>(value >> shift));
    }
}

void append_u64(std::vector<std::uint8_t>& bytes, std::uint64_t value) {
    for (int shift = 0; shift < 64; shift += 8) {
        bytes.push_back(static_cast<std::uint8_t>(value >> shift));
    }
}

void append_f32(std::vector<std::uint8_t>& bytes, float value) {
    append_u32(bytes, std::bit_cast<std::uint32_t>(value));
}

std::uint16_t read_u16(std::span<const std::uint8_t> bytes,
                       std::size_t& offset) {
    const auto value = static_cast<std::uint16_t>(bytes[offset]) |
                       (static_cast<std::uint16_t>(bytes[offset + 1U]) << 8U);
    offset += 2U;
    return static_cast<std::uint16_t>(value);
}

std::uint32_t read_u32(std::span<const std::uint8_t> bytes,
                       std::size_t& offset) {
    std::uint32_t value = 0;
    for (int shift = 0; shift < 32; shift += 8) {
        value |= static_cast<std::uint32_t>(bytes[offset++]) << shift;
    }
    return value;
}

std::uint64_t read_u64(std::span<const std::uint8_t> bytes,
                       std::size_t& offset) {
    std::uint64_t value = 0;
    for (int shift = 0; shift < 64; shift += 8) {
        value |= static_cast<std::uint64_t>(bytes[offset++]) << shift;
    }
    return value;
}

float read_f32(std::span<const std::uint8_t> bytes, std::size_t& offset) {
    return std::bit_cast<float>(read_u32(bytes, offset));
}

std::vector<std::uint8_t> read_file(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("unable to open NNUE file '" + path.string() +
                                 "'");
    }
    input.seekg(0, std::ios::end);
    const auto end = input.tellg();
    if (end < 0) {
        malformed(path, "unable to determine file size");
    }
    input.seekg(0, std::ios::beg);
    std::vector<std::uint8_t> bytes(static_cast<std::size_t>(end));
    if (!bytes.empty()) {
        input.read(reinterpret_cast<char*>(bytes.data()),
                   static_cast<std::streamsize>(bytes.size()));
    }
    if (!input || input.gcount() != static_cast<std::streamsize>(bytes.size())) {
        malformed(path, "truncated file");
    }
    return bytes;
}

std::size_t transformer_count(const NetworkParameters& parameters) {
    return 2U * parameters.accumulator_size +
           2U * parameters.feature_count * parameters.accumulator_size;
}

std::size_t dense_count(const NetworkParameters& parameters) {
    return parameters.hidden_size * parameters.accumulator_size * 2U +
           parameters.hidden_size +
           parameters.hidden_size * parameters.hidden_size +
           parameters.hidden_size + parameters.hidden_size + 1U;
}

void validate_parameters(const NetworkParameters& parameters) {
    if (parameters.feature_count != kFeatureCount ||
        parameters.accumulator_size == 0U ||
        parameters.accumulator_size > kAccumulatorSize ||
        parameters.hidden_size == 0U || parameters.hidden_size > kHiddenSize) {
        throw std::invalid_argument("NNUE dimensions do not match HalfKP v1");
    }

    const auto expected_transformer =
        parameters.feature_count * parameters.accumulator_size;
    const auto expected_linear1 =
        parameters.hidden_size * parameters.accumulator_size * 2U;
    const auto expected_linear2 =
        parameters.hidden_size * parameters.hidden_size;
    if (parameters.white_bias.size() != parameters.accumulator_size ||
        parameters.black_bias.size() != parameters.accumulator_size ||
        parameters.white_transformer.size() != expected_transformer ||
        parameters.black_transformer.size() != expected_transformer ||
        parameters.linear1.size() != expected_linear1 ||
        parameters.linear1_bias.size() != parameters.hidden_size ||
        parameters.linear2.size() != expected_linear2 ||
        parameters.linear2_bias.size() != parameters.hidden_size ||
        parameters.output.size() != parameters.hidden_size) {
        throw std::invalid_argument("NNUE weight dimensions do not match");
    }
    if (!std::isfinite(parameters.output_bias) ||
        !std::isfinite(parameters.output_scale) ||
        parameters.output_scale <= 0.0F) {
        throw std::invalid_argument("NNUE output scale is invalid");
    }
}

void validate_scale(float scale, const char* name) {
    if (!std::isfinite(scale) || scale <= 0.0F) {
        throw std::invalid_argument(std::string("NNUE ") + name +
                                    " scale is invalid");
    }
}

std::int16_t quantize(float value, float scale) {
    const auto scaled = static_cast<double>(value) / scale;
    if (!std::isfinite(scaled) || scaled < -32768.0 || scaled > 32767.0) {
        throw std::invalid_argument("NNUE value does not fit int16");
    }
    const auto rounded = std::lround(scaled);
    if (rounded < -32768L || rounded > 32767L) {
        throw std::invalid_argument("NNUE value does not fit int16");
    }
    return static_cast<std::int16_t>(rounded);
}

void append_i16(std::vector<std::uint8_t>& bytes, std::int16_t value) {
    append_u16(bytes, static_cast<std::uint16_t>(value));
}

void append_values(std::vector<std::uint8_t>& payload,
                   const std::vector<float>& values, float scale) {
    for (const auto value : values) {
        append_i16(payload, quantize(value, scale));
    }
}

float read_scaled_i16(std::span<const std::uint8_t> payload,
                      std::size_t& offset, float scale) {
    const auto bits = read_u16(payload, offset);
    const auto value = std::bit_cast<std::int16_t>(bits);
    return static_cast<float>(value) * scale;
}

std::vector<float> read_values(std::span<const std::uint8_t> payload,
                               std::size_t& offset, std::size_t count,
                               float scale) {
    std::vector<float> values;
    values.reserve(count);
    for (std::size_t index = 0; index < count; ++index) {
        values.push_back(read_scaled_i16(payload, offset, scale));
    }
    return values;
}

WeightFileMetadata parse_metadata(std::span<const std::uint8_t> bytes,
                                  const std::filesystem::path& path) {
    if (bytes.size() < kWeightFileHeaderSize) {
        malformed(path, "truncated header");
    }
    const auto header = std::span<const std::uint8_t>(
        bytes.data(), static_cast<std::size_t>(kWeightFileHeaderSize));
    if (!std::equal(kWeightFileMagic.begin(), kWeightFileMagic.end(),
                    header.begin())) {
        malformed(path, "bad magic");
    }

    std::size_t offset = kWeightFileMagic.size();
    WeightFileMetadata metadata;
    metadata.version = read_u16(header, offset);
    if (metadata.version != kWeightFileVersion) {
        malformed(path, "unsupported version");
    }
    metadata.header_size = read_u16(header, offset);
    if (metadata.header_size != kWeightFileHeaderSize) {
        malformed(path, "unsupported header size");
    }
    metadata.feature_layout_id = read_u32(header, offset);
    if (metadata.feature_layout_id != kHalfKpFeatureLayoutId) {
        malformed(path, "unsupported feature layout");
    }

    metadata.feature_count = read_u32(header, offset);
    metadata.accumulator_size = read_u16(header, offset);
    metadata.hidden_size = read_u16(header, offset);
    metadata.transformer_bits = header[offset++];
    metadata.dense_bits = header[offset++];
    offset += 2U;
    metadata.scales.transformer = read_f32(header, offset);
    metadata.scales.dense = read_f32(header, offset);
    metadata.output_scale = read_f32(header, offset);
    metadata.payload_size = read_u64(header, offset);
    metadata.payload_checksum = read_u32(header, offset);
    offset += 4U;
    offset += 8U;

    if (metadata.transformer_bits != 16U || metadata.dense_bits != 16U) {
        malformed(path, "unsupported quantization");
    }
    if (metadata.feature_count != kFeatureCount ||
        metadata.accumulator_size == 0U ||
        metadata.accumulator_size > kAccumulatorSize ||
        metadata.hidden_size == 0U || metadata.hidden_size > kHiddenSize) {
        malformed(path, "weight dimensions do not match HalfKP v1");
    }
    if (!std::isfinite(metadata.scales.transformer) ||
        metadata.scales.transformer <= 0.0F ||
        !std::isfinite(metadata.scales.dense) || metadata.scales.dense <= 0.0F ||
        !std::isfinite(metadata.output_scale) || metadata.output_scale <= 0.0F) {
        malformed(path, "invalid quantization scale");
    }

    NetworkParameters dimensions;
    dimensions.feature_count = metadata.feature_count;
    dimensions.accumulator_size = metadata.accumulator_size;
    dimensions.hidden_size = metadata.hidden_size;
    const auto expected_payload =
        (transformer_count(dimensions) + dense_count(dimensions)) * 2U;
    if (metadata.payload_size != expected_payload) {
        malformed(path, "payload size does not match dimensions");
    }
    const auto expected_file_size =
        static_cast<std::uint64_t>(kWeightFileHeaderSize) +
        metadata.payload_size;
    if (static_cast<std::uint64_t>(bytes.size()) < expected_file_size) {
        malformed(path, "truncated payload");
    }
    if (static_cast<std::uint64_t>(bytes.size()) > expected_file_size) {
        malformed(path, "unexpected trailing data");
    }
    const auto payload = std::span<const std::uint8_t>(
        bytes.data() + kWeightFileHeaderSize,
        static_cast<std::size_t>(metadata.payload_size));
    if (crc32(payload) != metadata.payload_checksum) {
        malformed(path, "checksum failure");
    }
    return metadata;
}

}  // namespace

WeightFileMetadata WeightFile::inspect(const std::filesystem::path& path) {
    return parse_metadata(read_file(path), path);
}

NetworkParameters WeightFile::load(const std::filesystem::path& path) {
    const auto bytes = read_file(path);
    const auto metadata = parse_metadata(bytes, path);
    NetworkParameters parameters;
    parameters.feature_count = metadata.feature_count;
    parameters.accumulator_size = metadata.accumulator_size;
    parameters.hidden_size = metadata.hidden_size;
    parameters.output_scale = metadata.output_scale;
    const auto payload = std::span<const std::uint8_t>(
        bytes.data() + kWeightFileHeaderSize,
        static_cast<std::size_t>(metadata.payload_size));

    std::size_t offset = 0;
    parameters.white_bias =
        read_values(payload, offset, parameters.accumulator_size,
                    metadata.scales.transformer);
    parameters.black_bias =
        read_values(payload, offset, parameters.accumulator_size,
                    metadata.scales.transformer);
    const auto transformer_size =
        parameters.feature_count * parameters.accumulator_size;
    parameters.white_transformer =
        read_values(payload, offset, transformer_size,
                    metadata.scales.transformer);
    parameters.black_transformer =
        read_values(payload, offset, transformer_size,
                    metadata.scales.transformer);
    parameters.linear1 = read_values(
        payload, offset, parameters.hidden_size * parameters.accumulator_size * 2U,
        metadata.scales.dense);
    parameters.linear1_bias =
        read_values(payload, offset, parameters.hidden_size,
                    metadata.scales.dense);
    parameters.linear2 = read_values(
        payload, offset, parameters.hidden_size * parameters.hidden_size,
        metadata.scales.dense);
    parameters.linear2_bias =
        read_values(payload, offset, parameters.hidden_size,
                    metadata.scales.dense);
    parameters.output =
        read_values(payload, offset, parameters.hidden_size,
                    metadata.scales.dense);
    parameters.output_bias =
        read_scaled_i16(payload, offset, metadata.scales.dense);
    if (offset != payload.size()) {
        malformed(path, "payload decoding did not consume all data");
    }
    return parameters;
}

NnueNetwork WeightFile::load_network(const std::filesystem::path& path) {
    return NnueNetwork::from_parameters(load(path));
}

void WeightFile::save(const std::filesystem::path& path,
                      const NetworkParameters& parameters,
                      QuantizationScales scales) {
    validate_parameters(parameters);
    validate_scale(scales.transformer, "transformer");
    validate_scale(scales.dense, "dense");

    std::vector<std::uint8_t> payload;
    payload.reserve((transformer_count(parameters) + dense_count(parameters)) *
                    2U);
    append_values(payload, parameters.white_bias, scales.transformer);
    append_values(payload, parameters.black_bias, scales.transformer);
    append_values(payload, parameters.white_transformer, scales.transformer);
    append_values(payload, parameters.black_transformer, scales.transformer);
    append_values(payload, parameters.linear1, scales.dense);
    append_values(payload, parameters.linear1_bias, scales.dense);
    append_values(payload, parameters.linear2, scales.dense);
    append_values(payload, parameters.linear2_bias, scales.dense);
    append_values(payload, parameters.output, scales.dense);
    append_i16(payload, quantize(parameters.output_bias, scales.dense));

    std::vector<std::uint8_t> bytes;
    bytes.insert(bytes.end(), kWeightFileMagic.begin(), kWeightFileMagic.end());
    append_u16(bytes, kWeightFileVersion);
    append_u16(bytes, kWeightFileHeaderSize);
    append_u32(bytes, kHalfKpFeatureLayoutId);
    append_u32(bytes, static_cast<std::uint32_t>(parameters.feature_count));
    append_u16(bytes, static_cast<std::uint16_t>(parameters.accumulator_size));
    append_u16(bytes, static_cast<std::uint16_t>(parameters.hidden_size));
    bytes.push_back(16);
    bytes.push_back(16);
    append_u16(bytes, 0);
    append_f32(bytes, scales.transformer);
    append_f32(bytes, scales.dense);
    append_f32(bytes, parameters.output_scale);
    append_u64(bytes, payload.size());
    append_u32(bytes, crc32(payload));
    append_u32(bytes, 0);
    append_u64(bytes, 0);
    bytes.insert(bytes.end(), payload.begin(), payload.end());

    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    if (!output) {
        throw std::runtime_error("unable to create NNUE file '" +
                                 path.string() + "'");
    }
    output.write(reinterpret_cast<const char*>(bytes.data()),
                 static_cast<std::streamsize>(bytes.size()));
    if (!output) {
        throw std::runtime_error("unable to write NNUE file '" + path.string() +
                                 "'");
    }
}

}  // namespace nnue
