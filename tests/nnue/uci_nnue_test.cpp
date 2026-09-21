#include <cassert>
#include <chrono>
#include <filesystem>
#include <memory>
#include <sstream>
#include <string>

#include "eval/evaluator.hpp"
#include "nnue/nnue.hpp"
#include "nnue/weight_file.hpp"
#include "search/search.hpp"
#include "uci/uci.hpp"

namespace {

nnue::NetworkParameters constant_network() {
    nnue::NetworkParameters parameters;
    parameters.feature_count = nnue::kFeatureCount;
    parameters.accumulator_size = 4;
    parameters.hidden_size = 2;
    parameters.output_scale = 1.0F;
    parameters.white_bias.assign(parameters.accumulator_size, 0.0F);
    parameters.black_bias.assign(parameters.accumulator_size, 0.0F);
    const auto transformer_size =
        parameters.feature_count * parameters.accumulator_size;
    parameters.white_transformer.assign(transformer_size, 0.0F);
    parameters.black_transformer.assign(transformer_size, 0.0F);
    parameters.linear1.assign(
        parameters.hidden_size * parameters.accumulator_size * 2U, 0.0F);
    parameters.linear1_bias.assign(parameters.hidden_size, 0.0F);
    parameters.linear2.assign(
        parameters.hidden_size * parameters.hidden_size, 0.0F);
    parameters.linear2_bias.assign(parameters.hidden_size, 0.0F);
    parameters.output.assign(parameters.hidden_size, 0.0F);
    parameters.output_bias = 37.0F;
    return parameters;
}

std::filesystem::path write_network() {
    const auto path = std::filesystem::temp_directory_path() /
                      ("chess-engine-uci-nnue-" +
                       std::to_string(std::chrono::steady_clock::now()
                                          .time_since_epoch()
                                          .count()) +
                       ".nnue");
    nnue::WeightFile::save(path, constant_network());
    return path;
}

}  // namespace

int main() {
    const auto path = write_network();

    const auto network = std::make_shared<const nnue::NnueNetwork>(
        nnue::WeightFile::load_network(path));
    eval::Evaluator evaluator(network);
    assert(evaluator.uses_nnue());
    assert(evaluator.evaluate(chess::Position::startpos()) == 37);

    search::SearchStorage storage;
    storage.set_position(chess::Position::startpos());
    storage.set_evaluator(&evaluator);
    search::SearchLimits limits;
    limits.depth = 1;
    search::search(storage, limits);
    assert(storage.result().depth == 1);
    assert(storage.result().score == -37);

    evaluator.clear_nnue();
    assert(!evaluator.uses_nnue());
    assert(evaluator.evaluate(chess::Position::startpos()) != 37);

    uci::UciController controller;
    std::ostringstream protocol;
    std::ostringstream diagnostics;
    std::istringstream input(
        "setoption name NNUEFile value " + path.string() + "\n"
        "setoption name NNUEFile value " + path.string() + ".missing\n"
        "quit\n");
    assert(controller.run(input, protocol, diagnostics) == 0);

    assert(protocol.str().empty());
    assert(diagnostics.str().find("invalid option") != std::string::npos);
    assert(controller.options().nnue_file == path.string());

    std::istringstream clear("setoption name NNUEFile value\nquit\n");
    assert(controller.run(clear, protocol, diagnostics) == 0);
    assert(controller.options().nnue_file.empty());

    std::filesystem::remove(path);
}
