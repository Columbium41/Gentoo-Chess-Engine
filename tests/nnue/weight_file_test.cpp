#include <cassert>
#include <cstring>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "chess/position.hpp"
#include "nnue/nnue.hpp"
#include "nnue/weight_file.hpp"

namespace {

constexpr std::uint32_t kFeatureCount = 40960;
constexpr std::uint16_t kAccumulatorSize = 4;
constexpr std::uint16_t kHiddenSize = 2;
constexpr std::uint64_t kHeaderSize = 64;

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
    std::uint32_t bits = 0;
    static_assert(sizeof(bits) == sizeof(value));
    std::memcpy(&bits, &value, sizeof(bits));
    append_u32(bytes, bits);
}

std::uint32_t crc32(const std::vector<std::uint8_t>& bytes) {
    std::uint32_t crc = 0xffffffffU;
    for (const auto byte : bytes) {
        crc ^= byte;
        for (int bit = 0; bit < 8; ++bit) {
            crc = (crc >> 1) ^ (0xedb88320U &
                                (0U - (crc & 1U)));
        }
    }
    return ~crc;
}

std::filesystem::path write_binary_fixture() {
    std::vector<std::uint8_t> payload;
    const auto transformer_count =
        2U * kAccumulatorSize +
        2U * static_cast<std::uint32_t>(kFeatureCount) * kAccumulatorSize;
    const auto dense_count = 2U * kAccumulatorSize * kHiddenSize +
                             kHiddenSize + kHiddenSize * kHiddenSize +
                             kHiddenSize + kHiddenSize + 1U;
    payload.assign(static_cast<std::size_t>(transformer_count + dense_count) *
                       sizeof(std::int16_t),
                   0U);

    auto put_i16 = [&](std::size_t index, std::int16_t value) {
        const auto offset = index * sizeof(std::int16_t);
        payload[offset] = static_cast<std::uint8_t>(value);
        payload[offset + 1] = static_cast<std::uint8_t>(value >> 8);
    };
    const auto white_transformer_offset =
        2U * kAccumulatorSize;
    const auto black_transformer_offset =
        white_transformer_offset +
        static_cast<std::size_t>(kFeatureCount) * kAccumulatorSize;
    put_i16(white_transformer_offset + 2572U * kAccumulatorSize, 1);
    put_i16(black_transformer_offset + 2572U * kAccumulatorSize + 1U, 1);

    const auto dense_offset =
        static_cast<std::size_t>(transformer_count);
    put_i16(dense_offset + 0U, 1);
    put_i16(dense_offset + 9U, 1);
    put_i16(dense_offset + 18U + 0U, 1);
    put_i16(dense_offset + 18U + 3U, 1);
    put_i16(dense_offset + 24U + 0U, 1);
    put_i16(dense_offset + 24U + 1U, 2);

    std::vector<std::uint8_t> file;
    file.insert(file.end(), {'C', 'H', 'N', 'N', 'U', 'E', '0', '1'});
    append_u16(file, 1);
    append_u16(file, static_cast<std::uint16_t>(kHeaderSize));
    append_u32(file, 1);
    append_u32(file, kFeatureCount);
    append_u16(file, kAccumulatorSize);
    append_u16(file, kHiddenSize);
    file.push_back(16);
    file.push_back(16);
    append_u16(file, 0);
    append_f32(file, 1.0F);
    append_f32(file, 1.0F);
    append_f32(file, 1.0F);
    append_u64(file, payload.size());
    append_u32(file, crc32(payload));
    append_u32(file, 0);
    append_u64(file, 0);
    assert(file.size() == kHeaderSize);
    file.insert(file.end(), payload.begin(), payload.end());

    const auto path = std::filesystem::temp_directory_path() /
                      "chess-engine-nnue-quantized-test.nnue";
    std::ofstream output(path, std::ios::binary);
    assert(output);
    output.write(reinterpret_cast<const char*>(file.data()),
                 static_cast<std::streamsize>(file.size()));
    assert(output);
    return path;
}

std::vector<std::uint8_t> read_bytes(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    assert(input);
    input.seekg(0, std::ios::end);
    const auto size = input.tellg();
    assert(size >= 0);
    input.seekg(0, std::ios::beg);
    std::vector<std::uint8_t> bytes(static_cast<std::size_t>(size));
    input.read(reinterpret_cast<char*>(bytes.data()),
               static_cast<std::streamsize>(bytes.size()));
    assert(input);
    return bytes;
}

void write_bytes(const std::filesystem::path& path,
                 const std::vector<std::uint8_t>& bytes) {
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    assert(output);
    output.write(reinterpret_cast<const char*>(bytes.data()),
                 static_cast<std::streamsize>(bytes.size()));
    assert(output);
}

void assert_rejected(const std::filesystem::path& path,
                     const std::vector<std::uint8_t>& bytes,
                     const char* expected) {
    write_bytes(path, bytes);
    try {
        (void)nnue::WeightFile::load(path);
        assert(false);
    } catch (const std::runtime_error& error) {
        assert(std::string(error.what()).find(expected) != std::string::npos);
    }
    std::filesystem::remove(path);
}

}  // namespace

int main() {
    const auto path = write_binary_fixture();
    const auto metadata = nnue::WeightFile::inspect(path);
    assert(metadata.version == nnue::kWeightFileVersion);
    assert(metadata.scales.transformer == 1.0F);
    assert(metadata.scales.dense == 1.0F);
    const auto network = nnue::NnueNetwork::load(path);
    assert(network.evaluate(chess::Position::startpos()) == 1);

    const auto parameters = nnue::WeightFile::load(path);
    assert(parameters.feature_count == kFeatureCount);
    assert(parameters.accumulator_size == kAccumulatorSize);
    assert(parameters.hidden_size == kHiddenSize);
    assert(parameters.white_transformer[2572U * kAccumulatorSize] == 1.0F);
    assert(parameters.black_transformer[2572U * kAccumulatorSize + 1U] ==
           1.0F);

    const auto roundtrip = path.string() + ".roundtrip";
    nnue::WeightFile::save(roundtrip, parameters,
                           nnue::QuantizationScales{0.25F, 0.5F});
    assert(nnue::WeightFile::load_network(roundtrip)
               .evaluate(chess::Position::startpos()) == 1);
    std::filesystem::remove(roundtrip);

    auto signed_parameters = parameters;
    signed_parameters.white_bias[0] = -0.5F;
    const auto signed_roundtrip = path.string() + ".signed";
    nnue::WeightFile::save(signed_roundtrip, signed_parameters,
                           nnue::QuantizationScales{0.25F, 0.5F});
    assert(nnue::WeightFile::load(signed_roundtrip).white_bias[0] == -0.5F);
    std::filesystem::remove(signed_roundtrip);

    const auto bytes = read_bytes(path);
    auto overflowing_dequantization = bytes;
    overflowing_dequantization[32] = 0xffU;
    overflowing_dequantization[33] = 0xffU;
    overflowing_dequantization[34] = 0x7fU;
    overflowing_dequantization[35] = 0x7fU;
    assert_rejected(path.string() + ".overflow", overflowing_dequantization,
                    "finite");

    auto reduced_fixture = parameters;
    reduced_fixture.feature_count /= 2U;
    reduced_fixture.white_transformer.resize(
        reduced_fixture.feature_count * reduced_fixture.accumulator_size);
    reduced_fixture.black_transformer.resize(
        reduced_fixture.feature_count * reduced_fixture.accumulator_size);
    bool rejected_reduced_binary = false;
    try {
        nnue::WeightFile::save(path.string() + ".reduced", reduced_fixture);
    } catch (const std::invalid_argument&) {
        rejected_reduced_binary = true;
    }
    assert(rejected_reduced_binary);

    auto bad_magic = bytes;
    bad_magic[0] = 'X';
    assert_rejected(path.string() + ".bad-magic", bad_magic, "bad magic");

    auto bad_version = bytes;
    bad_version[8] = 2;
    assert_rejected(path.string() + ".bad-version", bad_version,
                    "unsupported version");

    auto bad_dimensions = bytes;
    bad_dimensions[17] = 0;
    assert_rejected(path.string() + ".bad-dimensions", bad_dimensions,
                    "dimensions");

    auto truncated = bytes;
    truncated.pop_back();
    assert_rejected(path.string() + ".truncated", truncated, "truncated");

    auto trailing = bytes;
    trailing.push_back(0);
    assert_rejected(path.string() + ".trailing", trailing, "trailing");

    assert_rejected(path.string() + ".empty", {}, "truncated header");
    assert_rejected(path.string() + ".short-header",
                    std::vector<std::uint8_t>(bytes.begin(), bytes.begin() + 40),
                    "truncated header");

    // A header-only file claiming an enormous payload is rejected from the
    // header alone, without allocating the claimed payload.
    auto huge_claim = std::vector<std::uint8_t>(
        bytes.begin(), bytes.begin() + static_cast<std::ptrdiff_t>(kHeaderSize));
    for (std::size_t index = 0; index < 8; ++index) {
        huge_claim[40 + index] = 0xffU;
    }
    assert_rejected(path.string() + ".huge", huge_claim,
                    "payload size does not match dimensions");

    auto header_only = std::vector<std::uint8_t>(
        bytes.begin(), bytes.begin() + static_cast<std::ptrdiff_t>(kHeaderSize));
    assert_rejected(path.string() + ".header-only", header_only,
                    "truncated payload");

    auto infinite_output_scale = bytes;
    infinite_output_scale[36] = 0;
    infinite_output_scale[37] = 0;
    infinite_output_scale[38] = 0x80U;
    infinite_output_scale[39] = 0x7fU;
    assert_rejected(path.string() + ".inf-scale", infinite_output_scale,
                    "invalid quantization scale");

    auto bad_checksum = bytes;
    bad_checksum[kHeaderSize] ^= 1U;
    assert_rejected(path.string() + ".bad-checksum", bad_checksum,
                    "checksum");

    std::filesystem::remove(path);
}
