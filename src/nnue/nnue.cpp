#include "nnue/nnue.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

#include "nnue/accumulator.hpp"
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
        !finite(parameters.linear2_bias) || !finite(parameters.output)) {
        throw std::invalid_argument("NNUE weights must be finite");
    }
}

NnueNetwork::NnueNetwork(NetworkParameters parameters)
    : parameters_(std::move(parameters)),
      identity_(std::make_shared<NetworkIdentity>()),
      revision_(next_revision()) {}

NnueNetwork::NnueNetwork(const NnueNetwork& other)
    : parameters_(other.parameters_),
      identity_(std::make_shared<NetworkIdentity>()),
      revision_(next_revision()) {}

NnueNetwork& NnueNetwork::operator=(const NnueNetwork& other) {
    if (this != &other) {
        parameters_ = other.parameters_;
        identity_ = std::make_shared<NetworkIdentity>();
        revision_ = next_revision();
    }
    return *this;
}

NnueNetwork::NnueNetwork(NnueNetwork&& other)
    : parameters_(std::move(other.parameters_)),
      identity_(std::make_shared<NetworkIdentity>()),
      revision_(next_revision()) {
    other.identity_.reset();
    other.revision_ = next_revision();
}

NnueNetwork& NnueNetwork::operator=(NnueNetwork&& other) {
    if (this != &other) {
        auto identity = std::make_shared<NetworkIdentity>();
        parameters_ = std::move(other.parameters_);
        identity_ = std::move(identity);
        revision_ = next_revision();
        other.identity_.reset();
        other.revision_ = next_revision();
    }
    return *this;
}

NnueNetwork NnueNetwork::from_parameters(NetworkParameters parameters) {
    validate_parameters(parameters);
    return NnueNetwork(std::move(parameters));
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

float reference_evaluate_accumulator(const NetworkParameters& parameters,
                           const Accumulator& accumulator,
                           chess::Color side_to_move) {
    std::array<float, kMaxAccumulatorSize * 2U> input{};
    const auto white = accumulator.values(chess::Color::White);
    const auto black = accumulator.values(chess::Color::Black);
    const auto first = side_to_move == chess::Color::White ? white : black;
    const auto second = side_to_move == chess::Color::White ? black : white;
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
    for (std::size_t row = 0; row < parameters.hidden_size; ++row) {
        float value = parameters.linear1_bias[row];
        const auto offset = row * input_size;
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
        float value = parameters.linear2_bias[row];
        const auto offset = row * parameters.hidden_size;
        for (std::size_t column = 0; column < parameters.hidden_size;
             ++column) {
            value += parameters.linear2[offset + column] * hidden[column];
        }
        if (!std::isfinite(value)) {
            throw std::runtime_error("NNUE output layer is non-finite");
        }
        second_hidden[row] = std::clamp(value, 0.0F, 1.0F);
    }

    float output = parameters.output_bias;
    for (std::size_t index = 0; index < parameters.hidden_size; ++index) {
        output += parameters.output[index] * second_hidden[index];
    }
    const auto score = output * parameters.output_scale;
    if (!std::isfinite(score)) {
        throw std::runtime_error("NNUE inference produced a non-finite score");
    }
    return score;
}

// Each dense row is accumulated in kLanes independent partial sums so the
// compiler can vectorize it without reassociation flags (-ffast-math).
// 16 lanes (four 4-wide vectors) measured ~20% faster than 8 or 32 on
// Apple M1: enough independent multiply-add chains to hide their latency.
constexpr std::size_t kLanes = 16;

using Lanes = std::array<float, kLanes>;

// bias + tail columns (serial) + lane partial sums (in lane order).
float finish_row(float bias, const float* weights, const float* input,
                 std::size_t column, std::size_t size,
                 const Lanes& lanes) noexcept {
    float value = bias;
    for (; column < size; ++column) {
        value += weights[column] * input[column];
    }
    for (const float lane : lanes) {
        value += lane;
    }
    return value;
}

float dot_row(const float* weights, const float* input, std::size_t size,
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

float evaluate_accumulator(const NetworkParameters& parameters,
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

    const auto input_size = size * 2U;
    const auto hidden_size = parameters.hidden_size;
    alignas(64) std::array<float, kHiddenSize> hidden;
    dense(parameters.linear1.data(), parameters.linear1_bias.data(),
          input.data(), input_size, hidden_size, hidden.data());
    for (std::size_t row = 0; row < hidden_size; ++row) {
        if (!std::isfinite(hidden[row])) {
            throw std::runtime_error("NNUE hidden layer is non-finite");
        }
        hidden[row] = std::clamp(hidden[row], 0.0F, 1.0F);
    }

    alignas(64) std::array<float, kHiddenSize> second_hidden;
    dense(parameters.linear2.data(), parameters.linear2_bias.data(),
          hidden.data(), hidden_size, hidden_size, second_hidden.data());
    for (std::size_t row = 0; row < hidden_size; ++row) {
        if (!std::isfinite(second_hidden[row])) {
            throw std::runtime_error("NNUE output layer is non-finite");
        }
        second_hidden[row] = std::clamp(second_hidden[row], 0.0F, 1.0F);
    }

    const float output =
        dot_row(parameters.output.data(), second_hidden.data(), hidden_size,
                parameters.output_bias);
    const auto score = output * parameters.output_scale;
    if (!std::isfinite(score)) {
        throw std::runtime_error("NNUE inference produced a non-finite score");
    }
    return score;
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
    Accumulator accumulator(*this);
    accumulator.rebuild(position);
    return evaluate_accumulator(parameters_, accumulator, position.side_to_move());
}

Score NnueNetwork::evaluate(const chess::Position& position) const {
    return rounded_score(evaluate_float(position));
}

float NnueNetwork::evaluate_float(const Accumulator& accumulator,
                                  chess::Color side_to_move) const {
    if (!accumulator.is_compatible(*this)) {
        throw std::invalid_argument("NNUE accumulator belongs to another network");
    }
    return evaluate_accumulator(parameters_, accumulator, side_to_move);
}

float reference_evaluate_float(const NnueNetwork& network,
                               const Accumulator& accumulator,
                               chess::Color side_to_move) {
    if (!accumulator.is_compatible(network)) {
        throw std::invalid_argument("NNUE accumulator belongs to another network");
    }
    return reference_evaluate_accumulator(network.parameters(), accumulator,
                                          side_to_move);
}

Score NnueNetwork::evaluate(const Accumulator& accumulator,
                            chess::Color side_to_move) const {
    return rounded_score(evaluate_float(accumulator, side_to_move));
}

}  // namespace nnue
