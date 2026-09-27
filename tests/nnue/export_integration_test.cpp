#include <cassert>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <variant>
#include <vector>

#include "chess/fen.hpp"
#include "chess/position.hpp"
#include "nnue/nnue.hpp"
#include "nnue/weight_file.hpp"
#include "uci/uci.hpp"

namespace {

nnue::NetworkParameters fixture_parameters() {
    nnue::NetworkParameters parameters;
    parameters.accumulator_size = 4;
    parameters.hidden_size = 2;
    parameters.output_scale = 100.0F;
    parameters.white_bias.assign(parameters.accumulator_size, 0.0F);
    parameters.black_bias.assign(parameters.accumulator_size, 0.0F);
    const auto transformer_size =
        parameters.feature_count * parameters.accumulator_size;
    parameters.white_transformer.assign(transformer_size, 0.0F);
    parameters.black_transformer.assign(transformer_size, 0.0F);
    parameters.linear1.assign(
        parameters.hidden_size * parameters.accumulator_size * 2U, 0.0F);
    parameters.linear1_bias = {0.25F, 0.5F};
    parameters.linear2 = {1.0F, 0.0F, 0.0F, 1.0F};
    parameters.linear2_bias = {0.0F, 0.0F};
    parameters.output = {1.0F, 2.0F};
    parameters.output_bias = 0.0F;
    return parameters;
}

std::filesystem::path temporary_path() {
    return std::filesystem::temp_directory_path() /
           ("chess-engine-export-integration-" +
            std::to_string(std::chrono::steady_clock::now()
                               .time_since_epoch()
                               .count()) +
            ".nnue");
}

chess::Position position_from_fen(std::string_view fen) {
    auto parsed = chess::parse_fen(fen);
    assert(std::holds_alternative<chess::Position>(parsed));
    return std::get<chess::Position>(std::move(parsed));
}

void assert_parity_cases(const std::filesystem::path& cases_path,
                         const nnue::NnueNetwork& network,
                         double float_tolerance,
                         double integer_tolerance) {
    if (!std::isfinite(float_tolerance) || float_tolerance < 0.0 ||
        !std::isfinite(integer_tolerance) || integer_tolerance < 0.0) {
        throw std::invalid_argument(
            "parity tolerances must be finite and non-negative");
    }
    std::ifstream input(cases_path);
    if (!input) {
        throw std::runtime_error("unable to open parity cases '" +
                                 cases_path.string() + "'");
    }

    std::string line;
    std::size_t line_number = 0;
    std::size_t case_count = 0;
    while (std::getline(input, line)) {
        ++line_number;
        if (line.empty() || line.front() == '#') {
            continue;
        }
        const auto separator = line.find('\t');
        if (separator == std::string::npos) {
            throw std::runtime_error("parity case " +
                                     std::to_string(line_number) +
                                     " is missing its tab separator");
        }

        std::size_t parsed_characters = 0;
        const auto expected = std::stod(line.substr(0, separator),
                                        &parsed_characters);
        if (parsed_characters != separator || !std::isfinite(expected)) {
            throw std::runtime_error("parity case " +
                                     std::to_string(line_number) +
                                     " has an invalid expected score");
        }
        const auto fen = line.substr(separator + 1U);
        const auto parsed = chess::parse_fen(fen);
        if (!std::holds_alternative<chess::Position>(parsed)) {
            throw std::runtime_error("parity case " +
                                     std::to_string(line_number) +
                                     " has an invalid FEN");
        }
        const auto& position = std::get<chess::Position>(parsed);
        const auto float_actual = network.evaluate_float(position);
        if (std::abs(static_cast<double>(float_actual) - expected) >
            float_tolerance) {
            throw std::runtime_error(
                "float parity mismatch on case " +
                std::to_string(line_number) + ": expected " +
                std::to_string(expected) + ", got " +
                std::to_string(float_actual));
        }
        const auto integer_actual = network.evaluate(position);
        if (std::abs(static_cast<double>(integer_actual) - expected) >
            integer_tolerance) {
            throw std::runtime_error(
                "integer parity mismatch on case " +
                std::to_string(line_number) + ": expected " +
                std::to_string(expected) + ", got " +
                std::to_string(integer_actual));
        }
        ++case_count;
    }
    if (case_count == 0U) {
        throw std::runtime_error("parity cases file is empty");
    }
}

void assert_uci_loads_and_rejects_corruption(
    const std::filesystem::path& network_path) {
    uci::UciController controller;
    std::ostringstream protocol;
    std::ostringstream diagnostics;
    std::istringstream valid_input(
        "setoption name NNUEFile value " + network_path.string() + "\nquit\n");
    assert(controller.run(valid_input, protocol, diagnostics) == 0);
    assert(controller.options().nnue_file == network_path.string());
    assert(diagnostics.str().empty());

    const auto corrupt_path = network_path.string() + ".corrupt";
    std::ifstream source(network_path, std::ios::binary);
    std::vector<char> bytes((std::istreambuf_iterator<char>(source)),
                            std::istreambuf_iterator<char>());
    assert(bytes.size() > nnue::kWeightFileHeaderSize);
    bytes.back() ^= 1;
    {
        std::ofstream corrupted(corrupt_path, std::ios::binary);
        corrupted.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    }

    std::ostringstream bad_diagnostics;
    std::istringstream corrupt_input(
        "setoption name NNUEFile value " + network_path.string() + "\n"
        "setoption name NNUEFile value " + corrupt_path + "\nquit\n");
    assert(controller.run(corrupt_input, protocol, bad_diagnostics) == 0);
    assert(controller.options().nnue_file == network_path.string());
    assert(bad_diagnostics.str().find("checksum failure") != std::string::npos);
    std::filesystem::remove(corrupt_path);
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 1 && argc != 2 && argc != 4 && argc != 5) {
        std::cerr << "usage: nnue_export_integration_test [network [cases "
                     "float_tolerance [integer_tolerance]]]\n";
        return 2;
    }
    const auto path = argc > 1 ? std::filesystem::path(argv[1])
                               : temporary_path();
    if (argc == 1) {
        nnue::WeightFile::save(path, fixture_parameters(),
                               nnue::QuantizationScales{0.25F, 0.25F});
    }

    const auto metadata = nnue::WeightFile::inspect(path);
    assert(metadata.version == nnue::kWeightFileVersion);
    assert(metadata.header_size == nnue::kWeightFileHeaderSize);
    assert(metadata.feature_layout_id == nnue::kHalfKpFeatureLayoutId);
    assert(metadata.feature_count == nnue::kFeatureCount);
    assert(metadata.accumulator_size > 0U);
    assert(metadata.hidden_size > 0U);
    assert(metadata.transformer_bits == 16U);
    assert(metadata.dense_bits == 16U);
    assert(metadata.scales.transformer > 0.0F);
    assert(metadata.scales.dense > 0.0F);
    assert(metadata.payload_size > 0U);
    assert(metadata.output_scale > 0.0F);

    const auto parameters = nnue::WeightFile::load(path);
    assert(parameters.output_scale == metadata.output_scale);
    const auto network = nnue::NnueNetwork::from_parameters(parameters);
    assert_uci_loads_and_rejects_corruption(path);
    if (argc > 1) {
        if (argc == 4 || argc == 5) {
            try {
                const auto float_tolerance = std::stod(argv[3]);
                const auto integer_tolerance =
                    argc == 5 ? std::stod(argv[4]) : float_tolerance;
                assert_parity_cases(argv[2], network, float_tolerance,
                                    integer_tolerance);
            } catch (const std::exception& exception) {
                std::cerr << exception.what() << '\n';
                return 1;
            }
            return 0;
        }
        const auto white_to_move = position_from_fen(
            "8/8/8/8/8/8/1p6/K1k5 w - - 0 1");
        const auto black_to_move = position_from_fen(
            "8/8/8/8/8/8/1p6/K1k5 b - - 0 1");
        assert(network.evaluate(white_to_move) == 190);
        assert(network.evaluate(black_to_move) == 70);
    } else {
        const auto score = network.evaluate(chess::Position::startpos());
        assert(score == 125);
        std::filesystem::remove(path);
    }
}
