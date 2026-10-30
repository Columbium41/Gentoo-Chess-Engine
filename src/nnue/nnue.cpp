#include "nnue/nnue.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

#include "nnue/accumulator.hpp"
#include "nnue/integer_network.hpp"
#include "nnue/simd.hpp"
#include "nnue/v3.hpp"
#include "nnue/weight_file.hpp"

namespace nnue {

namespace {

constexpr const char* kMagic = "chess-engine-nnue-f32-v1";

std::uint64_t next_revision() noexcept {
    static std::atomic<std::uint64_t> counter{0};
    return counter.fetch_add(1, std::memory_order_relaxed) + 1U;
}

[[noreturn]] void malformed(const std::filesystem::path& path,
                            const std::string& detail) {
    throw std::runtime_error("invalid NNUE reference file '" + path.string() +
                             "': " + detail);
}

void expect_token(std::istream& input, const std::filesystem::path& path,
                  const char* expected) {
    std::string token;
    if (!(input >> token) || token != expected) {
        malformed(path, std::string("expected '") + expected + "'");
    }
}

std::size_t read_dimension(std::istream& input,
                           const std::filesystem::path& path,
                           const char* name, std::size_t maximum) {
    expect_token(input, path, name);
    std::size_t value = 0;
    if (!(input >> value) || value == 0U || value > maximum) {
        malformed(path, std::string("invalid ") + name);
    }
    return value;
}

void read_vector(std::istream& input, const std::filesystem::path& path,
                 const char* name, std::vector<float>& values) {
    for (auto& value : values) {
        if (!(input >> value) || !std::isfinite(value)) {
            malformed(path, std::string("invalid value in ") + name);
        }
    }
}

void read_feature_row(std::istream& input, const std::filesystem::path& path,
                      const char* name, std::vector<float>& transformer,
                      std::size_t feature_count,
                      std::size_t accumulator_size) {
    std::size_t feature = 0;
    if (!(input >> feature) || feature >= feature_count) {
        malformed(path, std::string("invalid feature in ") + name);
    }
    const auto offset = feature * accumulator_size;
    for (std::size_t channel = 0; channel < accumulator_size; ++channel) {
        float value = 0.0F;
        if (!(input >> value) || !std::isfinite(value)) {
            malformed(path, std::string("invalid value in ") + name);
        }
        transformer[offset + channel] = value;
    }
}

}  // namespace

void validate_parameters(const NetworkParameters& parameters,
                         bool allow_reduced_feature_fixture) {
    if (parameters.feature_count == 0U ||
        parameters.feature_count > kFeatureCount ||
        (!allow_reduced_feature_fixture &&
         parameters.feature_count != kFeatureCount) ||
        parameters.accumulator_size == 0U ||
        parameters.accumulator_size > kMaxAccumulatorSize ||
        parameters.hidden_size == 0U || parameters.hidden_size > kHiddenSize) {
        throw std::invalid_argument("NNUE dimensions exceed v1 limits");
    }
    const auto buckets = parameters.output_buckets;
    if (buckets == 0U || buckets > kMaxOutputBuckets) {
        throw std::invalid_argument("NNUE output bucket count is invalid");
    }
    const auto expected_transformer =
        parameters.feature_count * parameters.accumulator_size;
    const auto expected_linear1 =
        buckets * parameters.hidden_size * parameters.accumulator_size * 2U;
    const auto expected_linear2 =
        buckets * parameters.hidden_size * parameters.hidden_size;
    const auto expected_hidden = buckets * parameters.hidden_size;
    const auto expected_output_biases = buckets == 1U ? 0U : buckets;
    if (parameters.white_bias.size() != parameters.accumulator_size ||
        parameters.black_bias.size() != parameters.accumulator_size ||
        parameters.white_transformer.size() != expected_transformer ||
        parameters.black_transformer.size() != expected_transformer ||
        parameters.linear1.size() != expected_linear1 ||
        parameters.linear1_bias.size() != expected_hidden ||
        parameters.linear2.size() != expected_linear2 ||
        parameters.linear2_bias.size() != expected_hidden ||
        parameters.output.size() != expected_hidden ||
        parameters.bucket_output_bias.size() != expected_output_biases) {
        throw std::invalid_argument("NNUE weight dimensions do not match");
    }
    if (!std::isfinite(parameters.output_scale) ||
        parameters.output_scale <= 0.0F ||
        !std::isfinite(parameters.output_bias)) {
        throw std::invalid_argument("NNUE output parameters are invalid");
    }
    const auto finite = [](const std::vector<float>& values) {
        return std::all_of(values.begin(), values.end(),
                           [](float value) { return std::isfinite(value); });
    };
    if (!finite(parameters.white_bias) || !finite(parameters.black_bias) ||
        !finite(parameters.white_transformer) ||
        !finite(parameters.black_transformer) || !finite(parameters.linear1) ||
        !finite(parameters.linear1_bias) || !finite(parameters.linear2) ||
        !finite(parameters.linear2_bias) || !finite(parameters.output) ||
        !finite(parameters.bucket_output_bias)) {
        throw std::invalid_argument("NNUE weights must be finite");
    }
}

namespace {

// Per bucket, linear2 transposed to [input][kHiddenSize], then
// linear2_bias, each zero-padded past hidden_size (the dense_columns
// layout); bucket b's block starts at b * (hidden_size + 1) * kHiddenSize.
std::vector<float> transpose_linear2(const NetworkParameters& parameters) {
    const auto hidden = parameters.hidden_size;
    const auto block = (hidden + 1U) * kHiddenSize;
    std::vector<float> columns(parameters.output_buckets * block, 0.0F);
    for (std::size_t bucket = 0; bucket < parameters.output_buckets;
         ++bucket) {
        float* out = columns.data() + bucket * block;
        const float* weights =
            parameters.linear2.data() + bucket * hidden * hidden;
        const float* bias = parameters.linear2_bias.data() + bucket * hidden;
        for (std::size_t row = 0; row < hidden; ++row) {
            for (std::size_t column = 0; column < hidden; ++column) {
                out[column * kHiddenSize + row] = weights[row * hidden + column];
            }
            out[hidden * kHiddenSize + row] = bias[row];
        }
    }
    return columns;
}

}  // namespace

NnueNetwork::NnueNetwork(NetworkParameters parameters)
    : parameters_(std::move(parameters)),
      integer_(IntegerNetwork::build(parameters_)),
      linear2_columns_(transpose_linear2(parameters_)),
      identity_(std::make_shared<NetworkIdentity>()),
      revision_(next_revision()) {}

NnueNetwork::NnueNetwork(NetworkParameters parameters,
                         std::shared_ptr<const v3::Network> v3)
    : parameters_(std::move(parameters)), v3_(std::move(v3)),
      identity_(std::make_shared<NetworkIdentity>()),
      revision_(next_revision()) {}

NnueNetwork::NnueNetwork(const NnueNetwork& other)
    : parameters_(other.parameters_), integer_(other.integer_),
      linear2_columns_(other.linear2_columns_), v3_(other.v3_),
      identity_(std::make_shared<NetworkIdentity>()),
      revision_(next_revision()) {}

NnueNetwork& NnueNetwork::operator=(const NnueNetwork& other) {
    if (this != &other) {
        parameters_ = other.parameters_;
        integer_ = other.integer_;
        linear2_columns_ = other.linear2_columns_;
        v3_ = other.v3_;
        identity_ = std::make_shared<NetworkIdentity>();
        revision_ = next_revision();
    }
    return *this;
}

NnueNetwork::NnueNetwork(NnueNetwork&& other)
    : parameters_(std::move(other.parameters_)),
      integer_(std::move(other.integer_)),
      linear2_columns_(std::move(other.linear2_columns_)),
      v3_(std::move(other.v3_)),
      identity_(std::make_shared<NetworkIdentity>()),
      revision_(next_revision()) {
    other.integer_.reset();
    other.v3_.reset();
    other.identity_.reset();
    other.revision_ = next_revision();
}

NnueNetwork& NnueNetwork::operator=(NnueNetwork&& other) {
    if (this != &other) {
        auto identity = std::make_shared<NetworkIdentity>();
        parameters_ = std::move(other.parameters_);
        integer_ = std::move(other.integer_);
        linear2_columns_ = std::move(other.linear2_columns_);
        v3_ = std::move(other.v3_);
        identity_ = std::move(identity);
        revision_ = next_revision();
        other.integer_.reset();
        other.v3_.reset();
        other.identity_.reset();
        other.revision_ = next_revision();
    }
    return *this;
}

NnueNetwork NnueNetwork::from_parameters(NetworkParameters parameters) {
    validate_parameters(parameters);
    return NnueNetwork(std::move(parameters));
}

NnueNetwork NnueNetwork::from_v3(std::shared_ptr<const v3::Network> network) {
    if (network == nullptr) {
        throw std::invalid_argument("NNUE v3 network is missing");
    }
    v3::validate(*network);
    NetworkParameters dimensions;
    dimensions.feature_count = v3::kFeatureCount;
    dimensions.accumulator_size = network->accumulator_size;
    dimensions.hidden_size = v3::kFc1Outputs;
    dimensions.output_buckets = network->output_buckets;
    dimensions.output_scale = network->output_scale;
    dimensions.transformer_scale = 1.0F / v3::kTransformerScale;
    dimensions.dense_scale = 1.0F / v3::kDenseScale;
    return NnueNetwork(std::move(dimensions), std::move(network));
}

NnueNetwork NnueNetwork::load(const std::filesystem::path& weights) {
    {
        std::ifstream binary(weights, std::ios::binary);
        std::array<unsigned char, kWeightFileMagic.size()> magic{};
        if (binary.read(reinterpret_cast<char*>(magic.data()),
                        static_cast<std::streamsize>(magic.size())) &&
            std::equal(magic.begin(), magic.end(), kWeightFileMagic.begin())) {
            return WeightFile::load_network(weights);
        }
    }
    std::ifstream input(weights);
    if (!input) {
        throw std::runtime_error("unable to open NNUE file '" +
                                 weights.string() + "'");
    }

    std::string magic;
    if (!(input >> magic) || magic != kMagic) {
        malformed(weights, "bad magic");
    }

    NetworkParameters parameters;
    parameters.feature_count =
        read_dimension(input, weights, "feature_count", kFeatureCount);
    parameters.accumulator_size =
        read_dimension(input, weights, "accumulator_size", kMaxAccumulatorSize);
    parameters.hidden_size =
        read_dimension(input, weights, "hidden_size", kHiddenSize);

    expect_token(input, weights, "output_scale");
    if (!(input >> parameters.output_scale) ||
        !std::isfinite(parameters.output_scale)) {
        malformed(weights, "invalid output scale");
    }

    const auto transformer_size =
        parameters.feature_count * parameters.accumulator_size;
    parameters.white_bias.resize(parameters.accumulator_size);
    parameters.black_bias.resize(parameters.accumulator_size);
    parameters.white_transformer.assign(transformer_size, 0.0F);
    parameters.black_transformer.assign(transformer_size, 0.0F);
    parameters.linear1.resize(parameters.hidden_size *
                               parameters.accumulator_size * 2U);
    parameters.linear1_bias.resize(parameters.hidden_size);
    parameters.linear2.resize(parameters.hidden_size * parameters.hidden_size);
    parameters.linear2_bias.resize(parameters.hidden_size);
    parameters.output.resize(parameters.hidden_size);

    bool has_white_bias = false;
    bool has_black_bias = false;
    bool has_linear1 = false;
    bool has_linear1_bias = false;
    bool has_linear2 = false;
    bool has_linear2_bias = false;
    bool has_output = false;
    bool has_output_bias = false;

    std::string token;
    while (input >> token) {
        if (token == "white_bias") {
            for (auto& value : parameters.white_bias) {
                if (!(input >> value) || !std::isfinite(value)) {
                    malformed(weights, "invalid value in white_bias");
                }
            }
            has_white_bias = true;
        } else if (token == "black_bias") {
            for (auto& value : parameters.black_bias) {
                if (!(input >> value) || !std::isfinite(value)) {
                    malformed(weights, "invalid value in black_bias");
                }
            }
            has_black_bias = true;
        } else if (token == "white_feature") {
            read_feature_row(input, weights, "white_feature",
                             parameters.white_transformer,
                             parameters.feature_count,
                             parameters.accumulator_size);
        } else if (token == "black_feature") {
            read_feature_row(input, weights, "black_feature",
                             parameters.black_transformer,
                             parameters.feature_count,
                             parameters.accumulator_size);
        } else if (token == "linear1") {
            read_vector(input, weights, "linear1", parameters.linear1);
            has_linear1 = true;
        } else if (token == "linear1_bias") {
            read_vector(input, weights, "linear1_bias",
                        parameters.linear1_bias);
            has_linear1_bias = true;
        } else if (token == "linear2") {
            read_vector(input, weights, "linear2", parameters.linear2);
            has_linear2 = true;
        } else if (token == "linear2_bias") {
            read_vector(input, weights, "linear2_bias",
                        parameters.linear2_bias);
            has_linear2_bias = true;
        } else if (token == "output") {
            read_vector(input, weights, "output", parameters.output);
            has_output = true;
        } else if (token == "output_bias") {
            if (!(input >> parameters.output_bias) ||
                !std::isfinite(parameters.output_bias)) {
                malformed(weights, "invalid output_bias");
            }
            has_output_bias = true;
        } else if (token == "end") {
            break;
        } else {
            malformed(weights, "unknown section '" + token + "'");
        }
    }

    if (!input.eof() && input.fail()) {
        malformed(weights, "truncated file");
    }
    if (!has_white_bias || !has_black_bias || !has_linear1 ||
        !has_linear1_bias || !has_linear2 || !has_linear2_bias || !has_output ||
        !has_output_bias) {
        malformed(weights, "missing required section");
    }
    try {
        validate_parameters(parameters, true);
    } catch (const std::invalid_argument& exception) {
        malformed(weights, exception.what());
    }
    return NnueNetwork(std::move(parameters));
}

namespace {

// Quantized copy of `values`: each must be exactly float(int16) * scale, the
// value WeightFile::load decodes. Returns false otherwise.
bool quantize_exact(const std::vector<float>& values, float scale,
                    std::vector<std::int16_t>& out) {
    out.resize(values.size());
    const double inverse = 1.0 / static_cast<double>(scale);
    for (std::size_t index = 0; index < values.size(); ++index) {
        const float value = values[index];
        const double rounded =
            std::nearbyint(static_cast<double>(value) * inverse);
        if (!(rounded >= -32768.0 && rounded <= 32767.0)) {
            return false;
        }
        const auto integer = static_cast<std::int16_t>(rounded);
        if (static_cast<float>(integer) * scale != value) {
            return false;
        }
        out[index] = integer;
    }
    return true;
}

}  // namespace

std::shared_ptr<const IntegerNetwork> IntegerNetwork::build(
    const NetworkParameters& parameters) {
    const float transformer_scale = parameters.transformer_scale;
    const float dense_scale = parameters.dense_scale;
    if (!std::isfinite(transformer_scale) || !(transformer_scale > 0.0F) ||
        !std::isfinite(dense_scale) || !(dense_scale > 0.0F) ||
        parameters.hidden_size > kColumn) {
        return nullptr;
    }
    // clamp(value, 0, 1) becomes clamp(S, 0, input_limit): require
    // input_limit * transformer_scale == 1 to float precision.
    const double limit =
        std::round(1.0 / static_cast<double>(transformer_scale));
    if (limit < 1.0 || limit > 32767.0 ||
        std::fabs(limit * static_cast<double>(transformer_scale) - 1.0) >
            1.0e-6) {
        return nullptr;
    }

    auto network = std::make_shared<IntegerNetwork>();
    network->accumulator_size = parameters.accumulator_size;
    network->hidden_size = parameters.hidden_size;
    network->output_buckets = parameters.output_buckets;
    network->linear1_unit = static_cast<double>(transformer_scale) *
                            static_cast<double>(dense_scale);
    network->input_limit = static_cast<std::int16_t>(limit);
    if (!quantize_exact(parameters.white_bias, transformer_scale,
                        network->bias[0]) ||
        !quantize_exact(parameters.black_bias, transformer_scale,
                        network->bias[1]) ||
        !quantize_exact(parameters.white_transformer, transformer_scale,
                        network->transformer[0]) ||
        !quantize_exact(parameters.black_transformer, transformer_scale,
                        network->transformer[1])) {
        return nullptr;
    }
    std::vector<std::int16_t> linear1;
    if (!quantize_exact(parameters.linear1, dense_scale, linear1)) {
        return nullptr;
    }

    const auto inputs = 2U * parameters.accumulator_size;
    const auto bucket_weights = parameters.hidden_size * inputs;
    network->linear1_columns.assign(
        parameters.output_buckets * inputs * kColumn, 0);
    std::int32_t largest = 0;
    for (std::size_t bucket = 0; bucket < parameters.output_buckets;
         ++bucket) {
        const auto* weights = linear1.data() + bucket * bucket_weights;
        auto* columns =
            network->linear1_columns.data() + bucket * inputs * kColumn;
        for (std::size_t row = 0; row < parameters.hidden_size; ++row) {
            for (std::size_t column = 0; column < inputs; ++column) {
                const auto weight = weights[row * inputs + column];
                columns[column * kColumn + row] = weight;
                largest = std::max(
                    largest, std::abs(static_cast<std::int32_t>(weight)));
            }
        }
    }
    // Each int32 partial sum takes at most `chunk` products of magnitude
    // largest * input_limit, so it cannot overflow.
    const auto product = static_cast<std::int64_t>(largest) *
                         static_cast<std::int64_t>(network->input_limit);
    network->chunk =
        product == 0
            ? inputs
            : static_cast<std::size_t>(
                  std::numeric_limits<std::int32_t>::max() / product);

    // Each half's sum for a row lies in [-limit * negative, limit * positive]
    // (inputs are in [0, limit]); the fast form needs that width below 2^32
    // for every row of every bucket.
    const auto input_limit = static_cast<std::int64_t>(network->input_limit);
    bool modular = true;
    for (std::size_t bucket = 0; bucket < parameters.output_buckets;
         ++bucket) {
        const auto* weights = linear1.data() + bucket * bucket_weights;
        for (std::size_t half = 0; half < 2U; ++half) {
            for (std::size_t row = 0; row < parameters.hidden_size; ++row) {
                std::int64_t positive = 0;
                std::int64_t negative = 0;
                for (std::size_t column = half * parameters.accumulator_size;
                     column < (half + 1U) * parameters.accumulator_size;
                     ++column) {
                    const std::int64_t weight = weights[row * inputs + column];
                    (weight > 0 ? positive : negative) += weight;
                }
                modular = modular &&
                          (positive - negative) * input_limit < (1LL << 32);
                network->half_low[bucket][half][row] = negative * input_limit;
            }
        }
    }
    network->modular_halves = modular;
    return network;
}

namespace {

float bucket_output_bias(const NetworkParameters& parameters,
                         std::size_t bucket) noexcept {
    return parameters.output_buckets == 1U
               ? parameters.output_bias
               : parameters.bucket_output_bias[bucket];
}

// Bucket of the position an accumulator holds (it tracks the non-king
// piece count, popcount(occupied) - 2, per snapshot).
std::size_t accumulator_bucket(const NetworkParameters& parameters,
                               const Accumulator& accumulator) noexcept {
    return output_bucket(accumulator.non_king_pieces(),
                         parameters.output_buckets);
}

// The float path's input layer: clamp(value, 0, 1), side to move first.
float reference_evaluate_input(const NetworkParameters& parameters,
                               std::size_t bucket, const float* first,
                               const float* second) {
    std::array<float, kMaxAccumulatorSize * 2U> input{};
    for (std::size_t index = 0; index < parameters.accumulator_size; ++index) {
        if (!std::isfinite(first[index]) || !std::isfinite(second[index])) {
            throw std::runtime_error("NNUE accumulator is non-finite");
        }
        input[index] = std::clamp(first[index], 0.0F, 1.0F);
        input[parameters.accumulator_size + index] =
            std::clamp(second[index], 0.0F, 1.0F);
    }

    std::array<float, kHiddenSize> hidden{};
    const auto input_size = parameters.accumulator_size * 2U;
    const auto hidden_offset = bucket * parameters.hidden_size;
    for (std::size_t row = 0; row < parameters.hidden_size; ++row) {
        float value = parameters.linear1_bias[hidden_offset + row];
        const auto offset = (hidden_offset + row) * input_size;
        for (std::size_t column = 0; column < input_size; ++column) {
            value += parameters.linear1[offset + column] * input[column];
        }
        if (!std::isfinite(value)) {
            throw std::runtime_error("NNUE hidden layer is non-finite");
        }
        hidden[row] = std::clamp(value, 0.0F, 1.0F);
    }

    std::array<float, kHiddenSize> second_hidden{};
    for (std::size_t row = 0; row < parameters.hidden_size; ++row) {
        float value = parameters.linear2_bias[hidden_offset + row];
        const auto offset = (hidden_offset + row) * parameters.hidden_size;
        for (std::size_t column = 0; column < parameters.hidden_size;
             ++column) {
            value += parameters.linear2[offset + column] * hidden[column];
        }
        if (!std::isfinite(value)) {
            throw std::runtime_error("NNUE output layer is non-finite");
        }
        second_hidden[row] = std::clamp(value, 0.0F, 1.0F);
    }

    float output = bucket_output_bias(parameters, bucket);
    for (std::size_t index = 0; index < parameters.hidden_size; ++index) {
        output += parameters.output[hidden_offset + index] *
                  second_hidden[index];
    }
    const auto score = output * parameters.output_scale;
    if (!std::isfinite(score)) {
        throw std::runtime_error("NNUE inference produced a non-finite score");
    }
    return score;
}

float reference_evaluate_accumulator(const NetworkParameters& parameters,
                                     const Accumulator& accumulator,
                                     chess::Color side_to_move) {
    const auto size = parameters.accumulator_size;
    const auto bucket = accumulator_bucket(parameters, accumulator);
    const auto stm = side_to_move;
    const auto other =
        stm == chess::Color::White ? chess::Color::Black : chess::Color::White;
    if (!accumulator.is_integer()) {
        return reference_evaluate_input(parameters, bucket,
                                        accumulator.values(stm).data(),
                                        accumulator.values(other).data());
    }
    // Integer accumulator: the float path on the exact sums times the scale.
    std::array<float, kMaxAccumulatorSize> first{};
    std::array<float, kMaxAccumulatorSize> second{};
    const auto scale = static_cast<double>(parameters.transformer_scale);
    const auto first_values = accumulator.integer_values(stm);
    const auto second_values = accumulator.integer_values(other);
    for (std::size_t index = 0; index < size; ++index) {
        first[index] = static_cast<float>(
            static_cast<double>(first_values[index]) * scale);
        second[index] = static_cast<float>(
            static_cast<double>(second_values[index]) * scale);
    }
    return reference_evaluate_input(parameters, bucket, first.data(),
                                    second.data());
}

// Each dense row is accumulated in kLanes independent partial sums so the
// compiler can vectorize it without reassociation flags (-ffast-math).
// 16 lanes (four 4-wide vectors) measured ~20% faster than 8 or 32 on
// Apple M1: enough independent multiply-add chains to hide their latency.
constexpr std::size_t kLanes = 16;

using Lanes = std::array<float, kLanes>;

// Sizes below are std::size_t, or std::integral_constant for the fixed
// hidden width: the same expressions in the same order either way (so the
// same results), but constant trip counts let the compiler unroll and
// vectorize the narrow hidden layers fully.
using HiddenWidth = std::integral_constant<std::size_t, kHiddenSize>;

// bias + tail columns (serial) + lane partial sums (in lane order).
template <class Size>
float finish_row(float bias, const float* weights, const float* input,
                 std::size_t column, Size size, const Lanes& lanes) noexcept {
    float value = bias;
    for (; column < size; ++column) {
        value += weights[column] * input[column];
    }
    for (const float lane : lanes) {
        value += lane;
    }
    return value;
}

template <class Size>
float dot_row(const float* weights, const float* input, Size size,
              float bias) noexcept {
    Lanes lanes{};
    std::size_t column = 0;
    for (; column + kLanes <= size; column += kLanes) {
        for (std::size_t lane = 0; lane < kLanes; ++lane) {
            lanes[lane] += weights[column + lane] * input[column + lane];
        }
    }
    return finish_row(bias, weights, input, column, size, lanes);
}

// Computes four consecutive rows at once. Each row performs exactly the
// arithmetic of dot_row (same lanes, same order), so results are identical;
// interleaving rows gives the CPU independent multiply-add chains (~1.5x
// faster on Apple M1). Separate named lane arrays keep the compiler's SLP
// vectorizer working; a 2-D lane array measured ~2x slower.
constexpr std::size_t kRows = 4;

void dot_rows(const float* weights, const float* input, std::size_t size,
              const float* bias, float* out) noexcept {
    const float* weights0 = weights;
    const float* weights1 = weights + size;
    const float* weights2 = weights + 2U * size;
    const float* weights3 = weights + 3U * size;
    Lanes lanes0{};
    Lanes lanes1{};
    Lanes lanes2{};
    Lanes lanes3{};
    std::size_t column = 0;
    for (; column + kLanes <= size; column += kLanes) {
        for (std::size_t lane = 0; lane < kLanes; ++lane) {
            lanes0[lane] += weights0[column + lane] * input[column + lane];
        }
        for (std::size_t lane = 0; lane < kLanes; ++lane) {
            lanes1[lane] += weights1[column + lane] * input[column + lane];
        }
        for (std::size_t lane = 0; lane < kLanes; ++lane) {
            lanes2[lane] += weights2[column + lane] * input[column + lane];
        }
        for (std::size_t lane = 0; lane < kLanes; ++lane) {
            lanes3[lane] += weights3[column + lane] * input[column + lane];
        }
    }
    out[0] = finish_row(bias[0], weights0, input, column, size, lanes0);
    out[1] = finish_row(bias[1], weights1, input, column, size, lanes1);
    out[2] = finish_row(bias[2], weights2, input, column, size, lanes2);
    out[3] = finish_row(bias[3], weights3, input, column, size, lanes3);
}

// Dense layer: rows in blocks of kRows, remainder one row at a time.
void dense(const float* weights, const float* bias, const float* input,
           std::size_t size, std::size_t rows, float* out) noexcept {
    std::size_t row = 0;
    for (; row + kRows <= rows; row += kRows) {
        dot_rows(weights + row * size, input, size, bias + row, out + row);
    }
    for (; row < rows; ++row) {
        out[row] = dot_row(weights + row * size, input, size, bias[row]);
    }
}

// dense() for every row at once from the transposed weights `columns`
// ([input][kHiddenSize], then the bias, zero past the real rows), writing
// kHiddenSize outputs.
// Bit-identical to dense(): each row starts from its bias, adds the tail
// columns, then adds each lane sum (that lane's products over the column
// chunks, from zero) in lane order, with the same expressions. Only the
// loop order differs: lane by lane, with every step one vector operation
// across rows, instead of a serial lane reduction per row that bounded
// dense() on these narrow layers.
template <class Size>
void dense_columns(const float* columns, const float* input, Size size,
                   float* out) noexcept {
    constexpr auto kWidth = kHiddenSize;
    const std::size_t chunked = size - size % kLanes;
    const float* bias = columns + size * kWidth;
    for (std::size_t row = 0; row < kWidth; ++row) {
        out[row] = bias[row];
    }
    for (std::size_t column = chunked; column < size; ++column) {
        const float x = input[column];
        const float* weights = columns + column * kWidth;
        for (std::size_t row = 0; row < kWidth; ++row) {
            out[row] += weights[row] * x;
        }
    }
    for (std::size_t lane = 0; lane < kLanes; ++lane) {
        alignas(64) std::array<float, kWidth> sums{};
        for (std::size_t column = lane; column < chunked; column += kLanes) {
            const float x = input[column];
            const float* weights = columns + column * kWidth;
            for (std::size_t row = 0; row < kWidth; ++row) {
                sums[row] += weights[row] * x;
            }
        }
        for (std::size_t row = 0; row < kWidth; ++row) {
            out[row] += sums[row];
        }
    }
}

// Throws `message` unless every value is finite, then clamps each to
// [0, 1] exactly as std::clamp does. The check and the clamp are separate
// branch-free passes, so both vectorize; std::clamp next to an early-exit
// check compiled to two data-dependent branches per value. The check uses a
// non-short-circuit &, which also vectorizes.
template <class Size>
void check_and_clamp(float* values, Size size, const char* message) {
    bool finite = true;
    for (std::size_t index = 0; index < size; ++index) {
        finite &=
            std::fabs(values[index]) <= std::numeric_limits<float>::max();
    }
    if (!finite) {
        throw std::runtime_error(message);
    }
    for (std::size_t index = 0; index < size; ++index) {
        const float value = values[index];
        values[index] = value < 0.0F ? 0.0F : (1.0F < value ? 1.0F : value);
    }
}

// Second dense layer and output of `bucket` from the first layer's
// pre-clamp values; `linear2_columns` is linear2 in dense_columns'
// transposed layout (every bucket, see transpose_linear2). `hidden_size`
// is parameters.hidden_size.
template <class Size>
float evaluate_hidden_layers(const NetworkParameters& parameters,
                             const float* linear2_columns, std::size_t bucket,
                             float* hidden, Size hidden_size) {
    check_and_clamp(hidden, hidden_size, "NNUE hidden layer is non-finite");

    alignas(64) std::array<float, kHiddenSize> second_hidden;
    dense_columns(linear2_columns + bucket * (hidden_size + 1U) * kHiddenSize,
                  hidden, hidden_size, second_hidden.data());
    check_and_clamp(second_hidden.data(), hidden_size,
                    "NNUE output layer is non-finite");

    const float output =
        dot_row(parameters.output.data() + bucket * hidden_size,
                second_hidden.data(), hidden_size,
                bucket_output_bias(parameters, bucket));
    const auto score = output * parameters.output_scale;
    if (!std::isfinite(score)) {
        throw std::runtime_error("NNUE inference produced a non-finite score");
    }
    return score;
}

float evaluate_hidden(const NetworkParameters& parameters,
                      const float* linear2_columns, std::size_t bucket,
                      float* hidden) {
    if (parameters.hidden_size == kHiddenSize) {
        return evaluate_hidden_layers(parameters, linear2_columns, bucket,
                                      hidden, HiddenWidth{});
    }
    return evaluate_hidden_layers(parameters, linear2_columns, bucket, hidden,
                                  parameters.hidden_size);
}

float evaluate_accumulator(const NetworkParameters& parameters,
                           const float* linear2_columns,
                           const Accumulator& accumulator,
                           chess::Color side_to_move) {
    const auto size = parameters.accumulator_size;
    const auto white = accumulator.values(chess::Color::White);
    const auto black = accumulator.values(chess::Color::Black);
    const float* first =
        (side_to_move == chess::Color::White ? white : black).data();
    const float* second =
        (side_to_move == chess::Color::White ? black : white).data();
    // Only the first 2 * size entries are written and read.
    alignas(64) std::array<float, kMaxAccumulatorSize * 2U> input;
    for (std::size_t index = 0; index < size; ++index) {
        // A NaN propagates through clamp and the dense layers and is caught
        // by the hidden/output checks below; weights are finite at load.
        input[index] = std::clamp(first[index], 0.0F, 1.0F);
        input[size + index] = std::clamp(second[index], 0.0F, 1.0F);
    }

    const auto bucket = accumulator_bucket(parameters, accumulator);
    const auto hidden_offset = bucket * parameters.hidden_size;
    alignas(64) std::array<float, kHiddenSize> hidden;
    dense(parameters.linear1.data() + hidden_offset * size * 2U,
          parameters.linear1_bias.data() + hidden_offset, input.data(),
          size * 2U, parameters.hidden_size, hidden.data());
    return evaluate_hidden(parameters, linear2_columns, bucket, hidden.data());
}

#if !CHESS_NNUE_SIMD_KERNELS
using detail::kActiveTable;
using detail::kMaskBlock;

// Bit `lane` set when x[lane] != 0, for 8 inputs in [0, 32767]. SWAR on two
// little-endian 64-bit words: adding 0x7FFF to a 16-bit lane sets its top
// bit exactly when the lane is nonzero (no carry leaves the lane), and one
// multiply gathers the eight top bits into bits 48..55 (the other partial
// products land on distinct lower bits, so nothing carries into them).
// Compilers vectorize the plain loop poorly; this is about a third of the
// instructions.
std::uint32_t nonzero_mask(const std::int16_t* x) noexcept {
    if constexpr (std::endian::native == std::endian::little) {
        std::uint64_t low = 0;
        std::uint64_t high = 0;
        std::memcpy(&low, x, sizeof(low));
        std::memcpy(&high, x + 4, sizeof(high));
        constexpr std::uint64_t kAdd = 0x7FFF7FFF7FFF7FFFULL;
        constexpr std::uint64_t kTop = 0x8000800080008000ULL;
        const std::uint64_t bits = (((low + kAdd) & kTop) >> 15U) |
                                   (((high + kAdd) & kTop) >> 11U);
        constexpr std::uint64_t kGather = (1ULL << 48U) | (1ULL << 33U) |
                                          (1ULL << 18U) | (1ULL << 3U);
        return static_cast<std::uint32_t>((bits * kGather) >> 48U) & 0xFFU;
    } else {
        std::uint32_t mask = 0;
        for (std::size_t lane = 0; lane < kMaskBlock; ++lane) {
            mask |= static_cast<std::uint32_t>(x[lane] != 0) << lane;
        }
        return mask;
    }
}

// clamp(S, 0, limit) into int16 inputs, appending the indices (plus
// `offset`) of the nonzero ones to `active`; returns the new count. The
// clamp is one vectorized pass; then each block of 8 inputs forms a bit mask
// and appends all 8 table positions at once, keeping `counts[mask]` of them,
// so there is no per-input branch or serial append. `active` needs
// kMaskBlock entries of slack.
std::size_t clamp_inputs(const std::int32_t* values, std::size_t size,
                         std::int32_t limit, std::int16_t* out,
                         std::size_t offset, std::uint16_t* active,
                         std::size_t count) noexcept {
    for (std::size_t index = 0; index < size; ++index) {
        out[index] = static_cast<std::int16_t>(
            std::min(std::max(values[index], 0), limit));
    }
    std::size_t index = 0;
    for (; index + kMaskBlock <= size; index += kMaskBlock) {
        const auto mask = nonzero_mask(out + index);
        const auto base = static_cast<std::uint16_t>(offset + index);
        const auto& positions = kActiveTable.positions[mask];
        for (std::size_t lane = 0; lane < kMaskBlock; ++lane) {
            active[count + lane] =
                static_cast<std::uint16_t>(base + positions[lane]);
        }
        count += kActiveTable.counts[mask];
    }
    for (; index < size; ++index) {
        active[count] = static_cast<std::uint16_t>(offset + index);
        count += out[index] != 0 ? 1U : 0U;
    }
    return count;
}

// partial[h] += column[h] * x over the fixed padded column width; clang
// vectorizes the multiply-accumulate (int16 x int16 -> int32).
void add_column(std::int32_t* partial, const std::int16_t* column,
                std::int16_t x) noexcept {
    for (std::size_t row = 0; row < IntegerNetwork::kColumn; ++row) {
        partial[row] += static_cast<std::int32_t>(column[row]) *
                        static_cast<std::int32_t>(x);
    }
}

void add_two_columns(std::int32_t* partial, const std::int16_t* column0,
                     std::int16_t x0, const std::int16_t* column1,
                     std::int16_t x1) noexcept {
    for (std::size_t row = 0; row < IntegerNetwork::kColumn; ++row) {
        partial[row] += static_cast<std::int32_t>(column0[row]) *
                            static_cast<std::int32_t>(x0) +
                        static_cast<std::int32_t>(column1[row]) *
                            static_cast<std::int32_t>(x1);
    }
}

// Wrapping int16 x int16 product: it fits int32; the conversion to uint32
// (and later adds) are modular.
std::uint32_t wrapping_product(std::int16_t weight, std::int16_t x) noexcept {
    return static_cast<std::uint32_t>(static_cast<std::int32_t>(weight) *
                                      static_cast<std::int32_t>(x));
}

// One half's first-layer sums mod 2^32 into `out`. Alternate items go to
// two partials so each multiply-add chain is half as long (chain latency,
// not multiply throughput, bounds a single-partial loop); the partials are
// combined mod 2^32.
void half_sums(const std::int16_t* columns, const std::int16_t* input,
               const std::uint16_t* active, std::size_t count,
               std::uint32_t* out) noexcept {
    constexpr auto kColumn = IntegerNetwork::kColumn;
    alignas(64) std::array<std::uint32_t, kColumn> even{};
    alignas(64) std::array<std::uint32_t, kColumn> odd{};
    std::size_t item = 0;
    for (; item + 1U < count; item += 2U) {
        const auto index0 = active[item];
        const auto index1 = active[item + 1U];
        const std::int16_t* column0 = columns + index0 * kColumn;
        const std::int16_t* column1 = columns + index1 * kColumn;
        const auto x0 = input[index0];
        const auto x1 = input[index1];
        for (std::size_t row = 0; row < kColumn; ++row) {
            even[row] += wrapping_product(column0[row], x0);
            odd[row] += wrapping_product(column1[row], x1);
        }
    }
    if (item < count) {
        const auto index = active[item];
        const std::int16_t* column = columns + index * kColumn;
        for (std::size_t row = 0; row < kColumn; ++row) {
            even[row] += wrapping_product(column[row], input[index]);
        }
    }
    for (std::size_t row = 0; row < kColumn; ++row) {
        out[row] = even[row] + odd[row];
    }
}

// Exact first-layer sums of `count` active inputs over one bucket's
// `columns`, in int32 partials of at most `chunk` products flushed into
// int64 totals (each pair product is below 2^31, so no step overflows).
void chunked_sums(const IntegerNetwork& network, const std::int16_t* columns,
                  const std::int16_t* input, const std::uint16_t* active,
                  std::size_t count, std::int64_t* totals) noexcept {
    constexpr auto kColumn = IntegerNetwork::kColumn;
    for (std::size_t start = 0; start < count; start += network.chunk) {
        const auto end = std::min(count, start + network.chunk);
        alignas(64) std::array<std::int32_t, kColumn> partial{};
        std::size_t item = start;
        for (; item + 1U < end; item += 2U) {
            const auto index0 = active[item];
            const auto index1 = active[item + 1U];
            add_two_columns(partial.data(), columns + index0 * kColumn,
                            input[index0], columns + index1 * kColumn,
                            input[index1]);
        }
        if (item < end) {
            const auto index = active[item];
            add_column(partial.data(), columns + index * kColumn,
                       input[index]);
        }
        for (std::size_t row = 0; row < kColumn; ++row) {
            totals[row] += partial[row];
        }
    }
}

#endif  // !CHESS_NNUE_SIMD_KERNELS

}  // namespace

static_assert(IntegerNetwork::kColumn == simd::kColumnRows);

// Integer first layer: clamp the int32 accumulator into int16 inputs, skip
// the zero inputs (about half after the clamp), and add each active input's
// int16 weight column into exact integer sums, by halves mod 2^32 when the
// network allows it (IntegerNetwork::modular_halves), else chunked. The SIMD
// kernels (nnue/simd.hpp) compute the same exact sums from a compact list of
// the active inputs' values.
void first_layer_sums(const IntegerNetwork& network, std::size_t bucket,
                      const std::int32_t* first, const std::int32_t* second,
                      std::int64_t* totals) noexcept {
    constexpr auto kColumn = IntegerNetwork::kColumn;
    const auto size = network.accumulator_size;
    const std::int16_t* columns =
        network.linear1_columns.data() + bucket * 2U * size * kColumn;
    // Indices of the nonzero inputs, with clamp_inputs' slack.
    alignas(64) std::array<std::uint16_t,
                           kMaxAccumulatorSize * 2U + detail::kMaskBlock>
        active;
#if CHESS_NNUE_SIMD_KERNELS
    // The active inputs' values, parallel to `active`.
    alignas(64) std::array<std::int16_t,
                           kMaxAccumulatorSize * 2U + detail::kMaskBlock>
        values;
    const std::size_t first_count =
        simd::clamp_inputs(first, size, network.input_limit, 0U,
                           active.data(), values.data(), 0U);
    const std::size_t count =
        simd::clamp_inputs(second, size, network.input_limit, size,
                           active.data(), values.data(), first_count);
    const auto sums = [&](std::size_t start, std::size_t end,
                          std::uint32_t* out) {
        simd::sparse_columns(columns, active.data() + start,
                             values.data() + start, end - start, out);
    };
#else
    alignas(64) std::array<std::int16_t, kMaxAccumulatorSize * 2U> input;
    const std::size_t first_count =
        clamp_inputs(first, size, network.input_limit, input.data(), 0U,
                     active.data(), 0U);
    const std::size_t count =
        clamp_inputs(second, size, network.input_limit, input.data() + size,
                     size, active.data(), first_count);
    const auto sums = [&](std::size_t start, std::size_t end,
                          std::uint32_t* out) {
        half_sums(columns, input.data(), active.data() + start, end - start,
                  out);
    };
#endif

    if (network.modular_halves) {
        const auto& half_low = network.half_low[bucket];
        alignas(64) std::array<std::uint32_t, kColumn> first_sums;
        alignas(64) std::array<std::uint32_t, kColumn> second_sums;
        sums(0U, first_count, first_sums.data());
        sums(first_count, count, second_sums.data());
        // A half's true sum s lies in [low, low + width], width < 2^32, so
        // s - low == (s - low) mod 2^32, computed from the wrapped value.
        for (std::size_t row = 0; row < kColumn; ++row) {
            const auto low0 = half_low[0][row];
            const auto low1 = half_low[1][row];
            totals[row] =
                low0 +
                static_cast<std::int64_t>(static_cast<std::uint32_t>(
                    first_sums[row] - static_cast<std::uint32_t>(low0))) +
                low1 +
                static_cast<std::int64_t>(static_cast<std::uint32_t>(
                    second_sums[row] - static_cast<std::uint32_t>(low1)));
        }
        return;
    }
    std::fill_n(totals, kColumn, std::int64_t{0});
#if CHESS_NNUE_SIMD_KERNELS
    // Each chunk's exact sum fits int32, so its value mod 2^32 is exact.
    for (std::size_t start = 0; start < count; start += network.chunk) {
        alignas(64) std::array<std::uint32_t, kColumn> partial;
        sums(start, std::min(count, start + network.chunk), partial.data());
        for (std::size_t row = 0; row < kColumn; ++row) {
            totals[row] += static_cast<std::int32_t>(partial[row]);
        }
    }
#else
    chunked_sums(network, columns, input.data(), active.data(), count, totals);
#endif
}

namespace {

// Integer first layer and float hidden layers of one accumulator.
float evaluate_integer_accumulator(const NetworkParameters& parameters,
                                   const float* linear2_columns,
                                   const IntegerNetwork& network,
                                   const Accumulator& accumulator,
                                   chess::Color side_to_move) {
    const auto white = accumulator.integer_values(chess::Color::White);
    const auto black = accumulator.integer_values(chess::Color::Black);
    const bool white_first = side_to_move == chess::Color::White;
    const auto bucket = accumulator_bucket(parameters, accumulator);
    std::array<std::int64_t, IntegerNetwork::kColumn> totals;
    first_layer_sums(network, bucket, (white_first ? white : black).data(),
                     (white_first ? black : white).data(), totals.data());

    const float* bias =
        parameters.linear1_bias.data() + bucket * parameters.hidden_size;
    alignas(64) std::array<float, kHiddenSize> hidden;
    for (std::size_t row = 0; row < parameters.hidden_size; ++row) {
        hidden[row] = static_cast<float>(
            static_cast<double>(bias[row]) +
            static_cast<double>(totals[row]) * network.linear1_unit);
    }
    return evaluate_hidden(parameters, linear2_columns, bucket, hidden.data());
}

Score rounded_score(float value) {
    if (!std::isfinite(value)) {
        throw std::runtime_error("NNUE inference produced a non-finite score");
    }
    const auto bounded = std::clamp(value,
                                    -static_cast<float>(kNormalScoreLimit),
                                    static_cast<float>(kNormalScoreLimit));
    return static_cast<Score>(std::lround(bounded));
}

}  // namespace

float NnueNetwork::evaluate_float(const chess::Position& position) const {
    if (v3_ != nullptr) {
        return v3::runtime_units(*v3_, v3::evaluate_out(*v3_, position));
    }
    Accumulator accumulator(*this);
    // A one-off refresh never updates, so it needs no snapshot stack.
    accumulator.rebuild_unreserved(position);
    if (integer_ != nullptr) {
        return evaluate_integer_accumulator(parameters_,
                                            linear2_columns_.data(), *integer_,
                                            accumulator,
                                            position.side_to_move());
    }
    return evaluate_accumulator(parameters_, linear2_columns_.data(),
                                accumulator, position.side_to_move());
}

Score NnueNetwork::evaluate(const chess::Position& position) const {
    return rounded_score(evaluate_float(position));
}

float NnueNetwork::evaluate_float(const Accumulator& accumulator,
                                  chess::Color side_to_move) const {
    if (!accumulator.is_compatible(*this)) {
        throw std::invalid_argument("NNUE accumulator belongs to another network");
    }
    if (v3_ != nullptr) {
        assert(accumulator.v3_ == v3_.get());
        const bool white = side_to_move == chess::Color::White;
        const auto bucket =
            output_bucket(accumulator.non_king_pieces(), v3_->output_buckets);
        return v3::runtime_units(
            *v3_,
            v3::forward(*v3_,
                        accumulator.v3_values(white ? chess::Color::White
                                                    : chess::Color::Black)
                            .data(),
                        accumulator.v3_values(white ? chess::Color::Black
                                                    : chess::Color::White)
                            .data(),
                        bucket));
    }
    if (integer_ != nullptr) {
        assert(accumulator.integer_ == integer_.get());
        return evaluate_integer_accumulator(parameters_,
                                            linear2_columns_.data(), *integer_,
                                            accumulator, side_to_move);
    }
    return evaluate_accumulator(parameters_, linear2_columns_.data(),
                                accumulator, side_to_move);
}

float reference_evaluate_float(const NnueNetwork& network,
                               const Accumulator& accumulator,
                               chess::Color side_to_move) {
    if (!accumulator.is_compatible(network)) {
        throw std::invalid_argument("NNUE accumulator belongs to another network");
    }
    if (network.v3() != nullptr) {
        const auto& v3 = *network.v3();
        const bool white = side_to_move == chess::Color::White;
        return v3::runtime_units(
            v3, v3::forward_scalar(
                    v3,
                    accumulator.v3_values(white ? chess::Color::White
                                                : chess::Color::Black)
                        .data(),
                    accumulator.v3_values(white ? chess::Color::Black
                                                : chess::Color::White)
                        .data(),
                    output_bucket(accumulator.non_king_pieces(),
                                  v3.output_buckets)));
    }
    return reference_evaluate_accumulator(network.parameters(), accumulator,
                                          side_to_move);
}

Score NnueNetwork::evaluate(const Accumulator& accumulator,
                            chess::Color side_to_move) const {
    return rounded_score(evaluate_float(accumulator, side_to_move));
}

}  // namespace nnue
