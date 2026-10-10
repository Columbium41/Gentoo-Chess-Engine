#include <cassert>
#include <chrono>
#include <cstddef>
#include <filesystem>
#include <limits>
#include <memory>
#include <sstream>
#include <streambuf>
#include <string>
#include <thread>
#include <utility>

#include "eval/evaluator.hpp"
#include "chess/build_info.hpp"
#include "nnue/accumulator.hpp"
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
    parameters.output_scale = 100.0F;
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
    // 37 runtime units; search sees 800 * atanh(0.37) = 311 centipawns.
    parameters.output_bias = 0.37F;
    return parameters;
}

std::filesystem::path write_network() {
    const auto path = std::filesystem::temp_directory_path() /
                      ("chess-engine-uci-nnue-" +
                       std::to_string(std::chrono::steady_clock::now()
                                          .time_since_epoch()
                                          .count()) +
                       ".nnue");
    // A 0.01 dense scale stores the 0.37 output bias exactly.
    nnue::WeightFile::save(path, constant_network(),
                           nnue::QuantizationScales{1.0F, 0.01F});
    return path;
}

std::filesystem::path write_large_score_network() {
    auto parameters = constant_network();
    parameters.output_scale = 1000.0F;
    parameters.output_bias = 37.0F;  // teacher-space t = 37 saturates search
    const auto path = std::filesystem::temp_directory_path() /
                      ("chess-engine-uci-nnue-large-" +
                       std::to_string(std::chrono::steady_clock::now()
                                          .time_since_epoch()
                                          .count()) +
                       ".nnue");
    nnue::WeightFile::save(path, parameters,
                           nnue::QuantizationScales{1.0F, 0.01F});
    return path;
}


std::filesystem::path write_parameters(const char* stem,
                                       const nnue::NetworkParameters& parameters) {
    const auto path = std::filesystem::temp_directory_path() /
                      (std::string(stem) +
                       std::to_string(std::chrono::steady_clock::now()
                                          .time_since_epoch()
                                          .count()) +
                       ".nnue");
    nnue::WeightFile::save(path, parameters);
    return path;
}

// Every stored value is a small int16; output_scale is finite, but scaling a
// network output of 2 overflows float during inference.
constexpr float kOverflowScale = 3.0e38F;

// Loads and validates, then overflows during inference for every position.
nnue::NetworkParameters overflow_network() {
    auto parameters = constant_network();
    parameters.output_bias = 2.0F;
    parameters.output_scale = kOverflowScale;
    return parameters;
}

// Scores 0 without queens; overflows during inference when a queen exists.
nnue::NetworkParameters queen_overflow_network() {
    auto parameters = constant_network();
    parameters.output_bias = 0.0F;
    parameters.output_scale = kOverflowScale;
    const auto width = parameters.accumulator_size;
    for (chess::Square king = 0; king < 64U; ++king) {
        for (int relative = 0; relative < 2; ++relative) {
            for (chess::Square square = 0; square < 64U; ++square) {
                const auto index = nnue::feature_index(
                    king, relative, chess::PieceType::Queen, square);
                parameters.white_transformer[index * width] = 1.0F;
                parameters.black_transformer[index * width] = 1.0F;
            }
        }
    }
    parameters.linear1[0] = 1.0F;
    parameters.linear1[width] = 1.0F;
    parameters.linear2[0] = 1.0F;
    parameters.output[0] = 2.0F;
    return parameters;
}

std::size_t count(const std::string& text, const std::string& needle) {
    std::size_t total = 0;
    for (auto offset = text.find(needle); offset != std::string::npos;
         offset = text.find(needle, offset + needle.size())) {
        ++total;
    }
    return total;
}

std::string active(const std::filesystem::path& path) {
    return std::filesystem::absolute(path).lexically_normal().string();
}

// S30-07: runtime fallback is never labeled NNUE, is visible to harnesses as
// an `info string evaluator_status backend classical_fallback` record, and
// produces one bounded stderr diagnostic per failed session.
void assert_uci_reports_runtime_fallback(const std::filesystem::path& healthy) {
    const auto overflow = write_parameters("chess-engine-uci-overflow-",
                                           overflow_network());
    uci::UciController controller;
    std::ostringstream protocol;
    std::ostringstream diagnostics;
    DelayedInput buffer(
        "setoption name NNUEFile value " + overflow.string() + "\n"
        "isready\neval\neval\nisready\nposition startpos\ngo depth 2\nquit\n");
    std::istream input(&buffer);
    assert(controller.run(input, protocol, diagnostics) == 0);
    const auto output = protocol.str();
    const auto classical =
        eval::evaluate_classical(chess::Position::startpos());
    assert(output.find("info string evaluator_status backend nnue fallback_evals 0\n"
                       "info string evaluator nnue file " + active(overflow) +
                       "\nreadyok\n") != std::string::npos);
    assert(output.find("info string evaluator_status backend classical_fallback "
                       "fallback_evals 1\ninfo string eval raw_score " +
                       std::to_string(classical) +
                       " units classical_centipawns contract "
                       "classical-fallback-v1\n") != std::string::npos);
    assert(output.find("contract nnue-v1") == std::string::npos);
    assert(output.find("units integer_runtime_score") == std::string::npos);
    assert(output.find("info string evaluator classical_fallback file " +
                       active(overflow) + "\nreadyok\n") != std::string::npos);
    const auto go = output.rfind("readyok\n");
    const auto search_status = output.find(
        "info string evaluator_status backend classical_fallback", go);
    assert(search_status != std::string::npos);
    assert(search_status < output.find("bestmove ", go));
    assert(count(diagnostics.str(), "nnue failure: ") == 1U);
    assert(diagnostics.str().find(active(overflow)) != std::string::npos);
    assert(diagnostics.str().find("non-finite") != std::string::npos);

    // Loading a network starts a new, healthy session.
    protocol.str("");
    std::istringstream reload("setoption name NNUEFile value " +
                              healthy.string() + "\nisready\neval\nquit\n");
    assert(controller.run(reload, protocol, diagnostics) == 0);
    assert(protocol.str().find("info string evaluator_status backend nnue "
                               "fallback_evals 0\ninfo string evaluator nnue "
                               "file ") != std::string::npos);
    assert(protocol.str().find("contract nnue-v1\n") != std::string::npos);
    assert(protocol.str().find("classical_fallback") == std::string::npos);
    assert(count(diagnostics.str(), "nnue failure: ") == 1U);
    std::filesystem::remove(overflow);
}

// Position-specific failure: healthy NNUE eval at the root, then a queen
// promotion inside search triggers the fallback reported before bestmove.
void assert_uci_reports_search_specific_fallback() {
    const auto queen = write_parameters("chess-engine-uci-queen-",
                                        queen_overflow_network());
    uci::UciController controller;
    std::ostringstream protocol;
    std::ostringstream diagnostics;
    DelayedInput buffer(
        "setoption name NNUEFile value " + queen.string() + "\n"
        "position fen 4k3/P7/8/8/8/8/7p/4K3 w - - 0 1\neval\n"
        "go depth 3\nquit\n");
    std::istream input(&buffer);
    assert(controller.run(input, protocol, diagnostics) == 0);
    const auto output = protocol.str();
    assert(output.find("info string eval raw_score 0 units "
                       "integer_runtime_score contract nnue-v1\n") !=
           std::string::npos);
    const auto eval_end = output.find("contract nnue-v1\n");
    const auto status = output.find(
        "info string evaluator_status backend classical_fallback fallback_evals ",
        eval_end);
    assert(status != std::string::npos);
    assert(status < output.find("bestmove ", eval_end));
    assert(count(diagnostics.str(), "nnue failure: ") == 1U);

    protocol.str("");
    std::istringstream ready("isready\nquit\n");
    assert(controller.run(ready, protocol, diagnostics) == 0);
    assert(protocol.str().find("info string evaluator classical_fallback file " +
                               active(queen) + "\nreadyok\n") !=
           std::string::npos);
    assert(count(diagnostics.str(), "nnue failure: ") == 1U);
    std::filesystem::remove(queen);
}
// A controller's default network loads once, on its first run, and is the
// advertised NNUEFile default; an empty NNUEFile still selects classical.
void assert_default_network(const std::filesystem::path& path) {
    const auto active_path = active(path);
    uci::UciController controller{path};
    std::ostringstream protocol;
    std::ostringstream diagnostics;
    std::istringstream input("uci\nisready\neval\nquit\n");
    assert(controller.run(input, protocol, diagnostics) == 0);
    assert(protocol.str().find("option name NNUEFile type string default " +
                               path.string() + "\n") != std::string::npos);
    assert(protocol.str().find("info string evaluator nnue file " + active_path +
                               "\nreadyok\n") != std::string::npos);
    assert(protocol.str().find("contract nnue-v1\n") != std::string::npos);
    assert(controller.options().nnue_file == path.string());
    assert(diagnostics.str().empty());

    protocol.str("");
    std::istringstream clear("setoption name NNUEFile value\nisready\nquit\n");
    assert(controller.run(clear, protocol, diagnostics) == 0);
    assert(protocol.str().find("info string evaluator classical\nreadyok\n") !=
           std::string::npos);

    // A later run keeps the explicit classical choice; the default is not
    // reloaded, but it is still what the option advertises.
    protocol.str("");
    std::istringstream again("uci\nisready\nquit\n");
    assert(controller.run(again, protocol, diagnostics) == 0);
    assert(protocol.str().find("info string evaluator classical\nreadyok\n") !=
           std::string::npos);
    assert(protocol.str().find("option name NNUEFile type string default " +
                               path.string() + "\n") != std::string::npos);
    assert(diagnostics.str().empty());

    // A missing default is diagnosed once and the engine starts classical
    // with an empty advertised default.
    const auto missing = std::filesystem::path(path.string() + ".missing");
    uci::UciController fallback{missing};
    protocol.str("");
    std::istringstream ready("uci\nisready\nquit\n");
    assert(fallback.run(ready, protocol, diagnostics) == 0);
    assert(protocol.str().find("option name NNUEFile type string default "
                               "<empty>\n") != std::string::npos);
    assert(protocol.str().find("info string evaluator classical\nreadyok\n") !=
           std::string::npos);
    assert(fallback.options().nnue_file.empty());
    assert(count(diagnostics.str(), "nnue default unavailable: ") == 1U);
    assert(diagnostics.str().find(missing.string()) != std::string::npos);
    assert(diagnostics.str().find("; using classical\n") != std::string::npos);
    std::istringstream quit("quit\n");
    assert(fallback.run(quit, protocol, diagnostics) == 0);
    assert(count(diagnostics.str(), "nnue default unavailable: ") == 1U);
}
}  // namespace

int main() {
    const auto path = write_network();

    const auto network = std::make_shared<const nnue::NnueNetwork>(
        nnue::WeightFile::load_network(path));
    eval::Evaluator evaluator(network);
    assert(evaluator.uses_nnue());
    assert(evaluator.evaluate(chess::Position::startpos()) == 311);
    assert(evaluator.evaluate_runtime_units(chess::Position::startpos()) == 37);

    search::SearchStorage storage;
    storage.set_position(chess::Position::startpos());
    storage.set_evaluator(&evaluator);
    search::SearchLimits limits;
    limits.depth = 1;
    search::search(storage, limits);
    assert(storage.result().depth == 1);
    assert(storage.result().score == -311);

    evaluator.clear_nnue();
    assert(!evaluator.uses_nnue());
    assert(evaluator.evaluate(chess::Position::startpos()) != 311);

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

    assert_default_network(path);
    assert_uci_reports_runtime_fallback(path);
    assert_uci_reports_search_specific_fallback();

    std::filesystem::remove(path);
    std::filesystem::remove(large_path);
}
