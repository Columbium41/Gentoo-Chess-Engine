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

// Opened stream positioned after the fixed header plus the actual file size.
struct OpenedFile {
    std::ifstream input;
    std::uint64_t size = 0;
    std::vector<std::uint8_t> header;
};

OpenedFile open_file(const std::filesystem::path& path) {
    OpenedFile file;
    file.input.open(path, std::ios::binary);
    if (!file.input) {
        throw std::runtime_error("unable to open NNUE file '" + path.string() +
                                 "'");
    }
    file.input.seekg(0, std::ios::end);
    const auto end = file.input.tellg();
    if (end < 0) {
        malformed(path, "unable to determine file size");
    }
    file.size = static_cast<std::uint64_t>(end);
    file.input.seekg(0, std::ios::beg);
    const auto header_bytes = static_cast<std::size_t>(
        std::min<std::uint64_t>(file.size, kWeightFileHeaderSize));
    file.header.resize(header_bytes);
    if (header_bytes != 0U) {
        file.input.read(reinterpret_cast<char*>(file.header.data()),
                        static_cast<std::streamsize>(header_bytes));
    }
    if (!file.input ||
        file.input.gcount() != static_cast<std::streamsize>(header_bytes)) {
        malformed(path, "truncated file");
    }
    return file;
}

// Reads exactly payload_size bytes; the size was already validated against the
// v1 dimension-derived limit, so this allocation is bounded.
std::vector<std::uint8_t> read_payload(OpenedFile& file,
                                       const WeightFileMetadata& metadata,
                                       const std::filesystem::path& path) {
    std::vector<std::uint8_t> payload(
        static_cast<std::size_t>(metadata.payload_size));
    if (!payload.empty()) {
        file.input.read(reinterpret_cast<char*>(payload.data()),
                        static_cast<std::streamsize>(payload.size()));
    }
    if (!file.input ||
        file.input.gcount() != static_cast<std::streamsize>(payload.size())) {
        malformed(path, "truncated file");
    }
    if (crc32(payload) != metadata.payload_checksum) {
        malformed(path, "checksum failure");
    }
    return payload;
}

std::size_t transformer_count(const NetworkParameters& parameters) {
    return 2U * parameters.accumulator_size +
           2U * parameters.feature_count * parameters.accumulator_size;
}

std::size_t dense_count(const NetworkParameters& parameters) {
    return parameters.output_buckets *
           (parameters.hidden_size * parameters.accumulator_size * 2U +
            parameters.hidden_size +
            parameters.hidden_size * parameters.hidden_size +
            parameters.hidden_size + parameters.hidden_size + 1U);
}

void validate_scale(float scale, const char* name) {
    if (!std::isfinite(scale) || scale <= 0.0F) {
        throw std::invalid_argument(std::string("NNUE ") + name +
                                    " scale is invalid");
    }
}

void validate_binary_parameters(const NetworkParameters& parameters) {
    if (parameters.feature_count != kFeatureCount) {
        throw std::invalid_argument("NNUE binary requires HalfKP v1 features");
    }
    validate_parameters(parameters);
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

// Validates the fixed header and the actual file size only; no payload is read.
WeightFileMetadata parse_metadata(std::span<const std::uint8_t> bytes,
                                  std::uint64_t file_size,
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
    if (metadata.version != kWeightFileVersion &&
        metadata.version != kWeightFileBucketedVersion) {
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
    // Reserved in v1 (ignored there, as before); the bucket count in v2.
    const auto bucket_field = read_u16(header, offset);
    metadata.output_buckets =
        metadata.version == kWeightFileBucketedVersion ? bucket_field : 1U;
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
    if (metadata.feature_count != kFeatureCount) {
        malformed(path, "weight dimensions do not match HalfKP v1");
    }
    if (metadata.accumulator_size == 0U ||
        metadata.accumulator_size > kMaxAccumulatorSize) {
        malformed(path, "unsupported accumulator size " +
                            std::to_string(metadata.accumulator_size) +
                            " (supported: 1 to " +
                            std::to_string(kMaxAccumulatorSize) + ")");
    }
    if (metadata.hidden_size == 0U || metadata.hidden_size > kHiddenSize) {
        malformed(path, "unsupported hidden size " +
                            std::to_string(metadata.hidden_size) +
                            " (supported: 1 to " +
                            std::to_string(kHiddenSize) + ")");
    }
    if (metadata.version == kWeightFileBucketedVersion &&
        (metadata.output_buckets < 2U ||
         metadata.output_buckets > kMaxOutputBuckets)) {
        malformed(path, "unsupported version 2 output bucket count " +
                            std::to_string(metadata.output_buckets) +
                            " (supported: 2 to " +
                            std::to_string(kMaxOutputBuckets) + ")");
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
    dimensions.output_buckets = metadata.output_buckets;
    const auto expected_payload =
        (transformer_count(dimensions) + dense_count(dimensions)) * 2U;
    if (metadata.payload_size != expected_payload) {
        malformed(path, "payload size does not match dimensions");
    }
    const auto expected_file_size =
        static_cast<std::uint64_t>(kWeightFileHeaderSize) +
        metadata.payload_size;
    if (file_size < expected_file_size) {
        malformed(path, "truncated payload");
    }
    if (file_size > expected_file_size) {
        malformed(path, "unexpected trailing data");
    }
    return metadata;
}

}  // namespace

WeightFileMetadata WeightFile::inspect(const std::filesystem::path& path) {
    auto file = open_file(path);
    const auto metadata = parse_metadata(file.header, file.size, path);
    read_payload(file, metadata, path);
    return metadata;
}

NetworkParameters WeightFile::load(const std::filesystem::path& path) {
    auto file = open_file(path);
    const auto metadata = parse_metadata(file.header, file.size, path);
    const auto bytes = read_payload(file, metadata, path);
    NetworkParameters parameters;
    parameters.feature_count = metadata.feature_count;
    parameters.accumulator_size = metadata.accumulator_size;
    parameters.hidden_size = metadata.hidden_size;
    parameters.output_buckets = metadata.output_buckets;
    parameters.output_scale = metadata.output_scale;
    parameters.transformer_scale = metadata.scales.transformer;
    parameters.dense_scale = metadata.scales.dense;
    const std::span<const std::uint8_t> payload(bytes);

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
    const auto buckets = parameters.output_buckets;
    const auto hidden = buckets * parameters.hidden_size;
    parameters.linear1 = read_values(
        payload, offset, hidden * parameters.accumulator_size * 2U,
        metadata.scales.dense);
    parameters.linear1_bias =
        read_values(payload, offset, hidden, metadata.scales.dense);
    parameters.linear2 = read_values(
        payload, offset, hidden * parameters.hidden_size,
        metadata.scales.dense);
    parameters.linear2_bias =
        read_values(payload, offset, hidden, metadata.scales.dense);
    parameters.output =
        read_values(payload, offset, hidden, metadata.scales.dense);
    if (buckets == 1U) {
        parameters.output_bias =
            read_scaled_i16(payload, offset, metadata.scales.dense);
    } else {
        parameters.bucket_output_bias =
            read_values(payload, offset, buckets, metadata.scales.dense);
    }
    if (offset != payload.size()) {
        malformed(path, "payload decoding did not consume all data");
    }
    try {
        validate_parameters(parameters);
    } catch (const std::invalid_argument& exception) {
        malformed(path, exception.what());
    }
    return parameters;
}

NnueNetwork WeightFile::load_network(const std::filesystem::path& path) {
    return NnueNetwork::from_parameters(load(path));
}

void WeightFile::save(const std::filesystem::path& path,
                      const NetworkParameters& parameters,
                      QuantizationScales scales) {
    validate_binary_parameters(parameters);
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
    const bool bucketed = parameters.output_buckets > 1U;
    if (bucketed) {
        append_values(payload, parameters.bucket_output_bias, scales.dense);
    } else {
        append_i16(payload, quantize(parameters.output_bias, scales.dense));
    }

    std::vector<std::uint8_t> bytes;
    bytes.insert(bytes.end(), kWeightFileMagic.begin(), kWeightFileMagic.end());
    append_u16(bytes,
               bucketed ? kWeightFileBucketedVersion : kWeightFileVersion);
    append_u16(bytes, kWeightFileHeaderSize);
    append_u32(bytes, kHalfKpFeatureLayoutId);
    append_u32(bytes, static_cast<std::uint32_t>(parameters.feature_count));
    append_u16(bytes, static_cast<std::uint16_t>(parameters.accumulator_size));
    append_u16(bytes, static_cast<std::uint16_t>(parameters.hidden_size));
    bytes.push_back(16);
    bytes.push_back(16);
    append_u16(bytes, bucketed ? static_cast<std::uint16_t>(
                                     parameters.output_buckets)
                               : std::uint16_t{0});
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
