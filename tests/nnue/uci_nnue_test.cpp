#include <cassert>
#include <chrono>
#include <filesystem>
#include <memory>
#include <sstream>
#include <streambuf>
#include <string>
#include <thread>
#include <utility>

#include "eval/evaluator.hpp"
#include "chess/build_info.hpp"
#include "nnue/nnue.hpp"
#include "nnue/weight_file.hpp"
#include "search/search.hpp"
#include "uci/uci.hpp"

namespace {

class DelayedInput final : public std::streambuf {
public:
    explicit DelayedInput(std::string input)
        : input_(std::move(input)), delay_offset_(input_.find("quit")) {}

protected:
    int_type underflow() override {
        if (cursor_ == delay_offset_) {
            std::this_thread::sleep_for(std::chrono::milliseconds(250));
            delay_offset_ = std::string::npos;
        }
        if (cursor_ == input_.size()) {
            return traits_type::eof();
        }
        current_ = input_[cursor_++];
        setg(&current_, &current_, &current_ + 1);
        return traits_type::to_int_type(current_);
    }

private:
    std::string input_;
    std::size_t cursor_ = 0;
    std::size_t delay_offset_ = std::string::npos;
    char current_ = '\0';
};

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

std::filesystem::path write_large_score_network() {
    auto parameters = constant_network();
    parameters.output_scale = 1000.0F;
    const auto path = std::filesystem::temp_directory_path() /
                      ("chess-engine-uci-nnue-large-" +
                       std::to_string(std::chrono::steady_clock::now()
                                          .time_since_epoch()
                                          .count()) +
                       ".nnue");
    nnue::WeightFile::save(path, parameters);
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
        "isready\n"
        "eval\n"
        "setoption name NNUEFile value " + path.string() + ".missing\n"
        "isready\n"
        "quit\n");
    assert(controller.run(input, protocol, diagnostics) == 0);

    const auto active_path = std::filesystem::absolute(path).lexically_normal().string();
    const auto build_confirmation =
        "info string build type " + std::string(chess::build_info::type) +
        " identity " + std::string(chess::build_info::identity) + "\n";
    assert(protocol.str().find(build_confirmation) != std::string::npos);
    assert(protocol.str().find("info string evaluator nnue file " + active_path +
                               "\nreadyok\n") != std::string::npos);
    assert(protocol.str().find("info string eval raw_score 37 units integer_runtime_score contract nnue-v1\n") != std::string::npos);
    assert(protocol.str().find("readyok\ninfo string evaluator") ==
           std::string::npos);
    assert(protocol.str().find("info string evaluator classical") ==
           std::string::npos);
    assert(diagnostics.str().find("invalid option") != std::string::npos);
    assert(controller.options().nnue_file == path.string());

    protocol.str("");
    std::istringstream clear("setoption name NNUEFile value\nisready\neval\nquit\n");
    assert(controller.run(clear, protocol, diagnostics) == 0);
    assert(controller.options().nnue_file.empty());
    assert(protocol.str().find("info string evaluator classical\nreadyok\n") !=
           std::string::npos);
    assert(protocol.str().find("info string eval raw_score ") != std::string::npos);
    assert(protocol.str().find(" units classical_centipawns contract classical-v1\n") != std::string::npos);

    const auto large_path = write_large_score_network();
    uci::UciController large_controller;
    protocol.str("");
    DelayedInput large_buffer(
        "setoption name NNUEFile value " + large_path.string() +
        "\nposition startpos\ngo depth 1\nquit\n");
    std::istream large_input(&large_buffer);
    assert(large_controller.run(large_input, protocol, diagnostics) == 0);
    assert(protocol.str().find("score cp -10000") != std::string::npos);
    assert(protocol.str().find("score mate ") == std::string::npos);

    std::filesystem::remove(path);
    std::filesystem::remove(large_path);
}
