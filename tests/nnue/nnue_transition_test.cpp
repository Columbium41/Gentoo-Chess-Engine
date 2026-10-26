#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <iostream>
#include <istream>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <streambuf>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <variant>
#include <vector>

#include "chess/fen.hpp"
#include "chess/build_info.hpp"
#include "chess/parity_build_info.hpp"
#include "chess/movegen.hpp"
#include "eval/evaluator.hpp"
#include "nnue/accumulator.hpp"
#include "nnue/nnue.hpp"
#include "nnue/weight_file.hpp"
#include "search/search.hpp"
#include "search_test_access.hpp"
#include "uci/uci.hpp"

namespace {

using Clock = std::chrono::steady_clock;

constexpr std::size_t kBenchmarkRounds = 5;
constexpr std::size_t kPliesPerSequence = 64;

struct Transition {
    chess::Position before;
    chess::Move move;
    chess::Position after;
    chess::StateInfo state;
};

struct Sequence {
    std::vector<Transition> transitions;
};

struct BenchmarkResults {
    double full_refresh_evaluations_per_second = 0.0;
    double production_stateinfo_evaluations_per_second = 0.0;
    double reference_feature_diff_evaluations_per_second = 0.0;
    std::size_t evaluation_count = 0;
};

struct CommandLine {
    std::filesystem::path network;
    std::uint64_t seed = 0;
    bool has_network = false;
    std::filesystem::path scenarios;
    double scenario_float_tolerance = 0.0;
    double scenario_integer_tolerance = 0.0;
    bool scenarios_only = false;
};

chess::Position position_from_fen(const char* fen) {
    const auto parsed = chess::parse_fen(fen);
    assert(std::holds_alternative<chess::Position>(parsed));
    return std::get<chess::Position>(parsed);
}

std::filesystem::path temporary_path(std::string_view suffix) {
    const auto stamp = Clock::now().time_since_epoch().count();
    return std::filesystem::temp_directory_path() /
           ("chess-engine-nnue-transition-" + std::to_string(stamp) +
            std::string(suffix));
}

void write_file(const std::filesystem::path& path, std::string_view contents) {
    std::ofstream output(path);
    assert(output.good());
    output << contents;
    assert(output.good());
}

void remove_file(const std::filesystem::path& path) {
    std::error_code error;
    std::filesystem::remove(path, error);
}

nnue::NetworkParameters constant_parameters() {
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
    parameters.linear1_bias.assign(parameters.hidden_size, 0.0F);
    parameters.linear2.assign(
        parameters.hidden_size * parameters.hidden_size, 0.0F);
    parameters.linear2_bias.assign(parameters.hidden_size, 0.0F);
    parameters.output.assign(parameters.hidden_size, 0.0F);
    // 37 runtime units; search sees 800 * atanh(0.37) = 311 centipawns.
    parameters.output_bias = 0.37F;
    return parameters;
}

std::filesystem::path write_constant_network() {
    const auto path = temporary_path(".nnue");
    nnue::WeightFile::save(path, constant_parameters(),
                           nnue::QuantizationScales{0.25F, 0.01F});
    return path;
}

std::uint64_t next_random(std::uint64_t& state) noexcept {
    if (state == 0U) {
        state = 0x9e3779b97f4a7c15ULL;
    }
    state ^= state << 7U;
    state ^= state >> 9U;
    return state;
}

std::vector<Sequence> make_sequences(std::uint64_t seed) {
    constexpr std::array<const char*, 4> fens{{
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 1",
        "3q3k/8/8/8/8/8/8/3RK3 w - - 0 1",
        "8/8/3k4/8/8/3K4/4P3/8 w - - 0 1",
    }};

    std::vector<Sequence> sequences;
    sequences.reserve(fens.size());
    for (const auto* fen : fens) {
        auto current = position_from_fen(fen);
        Sequence sequence;
        sequence.transitions.reserve(kPliesPerSequence);
        for (std::size_t ply = 0; ply < kPliesPerSequence; ++ply) {
            const auto moves = chess::generate_legal_moves(current);
            if (moves.size == 0U) {
                break;
            }
            const auto choice = static_cast<std::uint16_t>(
                next_random(seed) % static_cast<std::uint64_t>(moves.size));
            const auto move = moves.moves[choice];
            auto after = current;
            chess::StateInfo state;
            chess::make_move(after, move, state);
            sequence.transitions.push_back(
                Transition{current, move, std::move(after), state});
            current = sequence.transitions.back().after;
        }
        if (!sequence.transitions.empty()) {
            sequences.push_back(std::move(sequence));
        }
    }
    return sequences;
}

std::size_t transition_count(const std::vector<Sequence>& sequences) {
    std::size_t count = 0;
    for (const auto& sequence : sequences) {
        count += sequence.transitions.size();
    }
    return count;
}

double median(std::vector<double> values) {
    assert(!values.empty());
    std::sort(values.begin(), values.end());
    return values[values.size() / 2U];
}

BenchmarkResults benchmark(const nnue::NnueNetwork& network,
                            const std::vector<Sequence>& sequences) {
    const auto count = transition_count(sequences);
    assert(count > 0U);
    std::vector<nnue::Score> full_refresh_scores;
    full_refresh_scores.reserve(count);
    for (const auto& sequence : sequences) {
        for (const auto& transition : sequence.transitions) {
            full_refresh_scores.push_back(network.evaluate(transition.after));
        }
    }

    std::vector<double> full_refresh_rates;
    std::vector<double> production_rates;
    std::vector<double> reference_rates;
    full_refresh_rates.reserve(kBenchmarkRounds);
    production_rates.reserve(kBenchmarkRounds);
    reference_rates.reserve(kBenchmarkRounds);

    for (std::size_t round = 0; round < kBenchmarkRounds; ++round) {
        volatile nnue::Score sink = 0;
        const auto started = Clock::now();
        for (const auto& sequence : sequences) {
            for (const auto& transition : sequence.transitions) {
                sink = sink + network.evaluate(transition.after);
            }
        }
        const auto elapsed = std::chrono::duration<double>(Clock::now() - started);
        if (sink == std::numeric_limits<nnue::Score>::min()) {
            std::cerr << "unexpected benchmark sink\n";
        }
        full_refresh_rates.push_back(static_cast<double>(count) /
                                     std::max(elapsed.count(), 1.0e-9));
    }

    for (std::size_t round = 0; round < kBenchmarkRounds; ++round) {
        volatile nnue::Score sink = 0;
        const auto started = Clock::now();
        for (const auto& sequence : sequences) {
            auto position = sequence.transitions.front().before;
            nnue::Accumulator accumulator(network);
            accumulator.rebuild(position);
            std::array<chess::StateInfo, kPliesPerSequence> states{};
            for (std::size_t index = 0; index < sequence.transitions.size();
                 ++index) {
                const auto& transition = sequence.transitions[index];
                states[index] = transition.state;
                chess::make_move(position, transition.move, states[index]);
                accumulator.update(position, transition.move, states[index]);
                const auto score = network.evaluate(
                    accumulator, position.side_to_move());
                sink = sink + score;
            }
            for (std::size_t index = sequence.transitions.size(); index > 0;
                 --index) {
                const auto& transition = sequence.transitions[index - 1U];
                chess::unmake_move(position, transition.move, states[index - 1U]);
                accumulator.restore(position, transition.move,
                                    states[index - 1U]);
            }
        }
        const auto elapsed = std::chrono::duration<double>(Clock::now() - started);
        if (sink == std::numeric_limits<nnue::Score>::min()) {
            std::cerr << "unexpected StateInfo benchmark sink\n";
        }
        production_rates.push_back(static_cast<double>(count) /
                                   std::max(elapsed.count(), 1.0e-9));
    }

    std::size_t reference_score_index = 0;
    for (const auto& sequence : sequences) {
        nnue::Accumulator accumulator(network);
        accumulator.rebuild(sequence.transitions.front().before);
        for (const auto& transition : sequence.transitions) {
            accumulator.update(transition.before, transition.move,
                               transition.after);
            assert(network.evaluate(accumulator,
                                   transition.after.side_to_move()) ==
                   full_refresh_scores[reference_score_index]);
            ++reference_score_index;
        }
    }
    assert(reference_score_index == count);

    std::size_t production_score_index = 0;
    for (const auto& sequence : sequences) {
        auto position = sequence.transitions.front().before;
        const auto root = position;
        nnue::Accumulator accumulator(network);
        accumulator.rebuild(position);
        std::array<chess::StateInfo, kPliesPerSequence> states{};
        for (std::size_t index = 0; index < sequence.transitions.size(); ++index) {
            const auto& transition = sequence.transitions[index];
            states[index] = transition.state;
            chess::make_move(position, transition.move, states[index]);
            accumulator.update(position, transition.move, states[index]);
            assert(position.fen() == transition.after.fen());
            assert(network.evaluate(accumulator, position.side_to_move()) ==
                   full_refresh_scores[production_score_index]);
            ++production_score_index;
        }
        for (std::size_t index = sequence.transitions.size(); index > 0; --index) {
            const auto& transition = sequence.transitions[index - 1U];
            chess::unmake_move(position, transition.move, states[index - 1U]);
            accumulator.restore(position, transition.move, states[index - 1U]);
        }
        assert(position.fen() == root.fen());
        assert(accumulator.equals_rebuild(position));
    }
    assert(production_score_index == count);

    for (std::size_t round = 0; round < kBenchmarkRounds; ++round) {
        volatile nnue::Score sink = 0;
        const auto started = Clock::now();
        for (const auto& sequence : sequences) {
            nnue::Accumulator accumulator(network);
            accumulator.rebuild(sequence.transitions.front().before);
            for (const auto& transition : sequence.transitions) {
                accumulator.update(transition.before, transition.move,
                                   transition.after);
                sink = sink + network.evaluate(
                    accumulator, transition.after.side_to_move());
            }
        }
        const auto elapsed = std::chrono::duration<double>(Clock::now() - started);
        if (sink == std::numeric_limits<nnue::Score>::min()) {
            std::cerr << "unexpected reference benchmark sink\n";
        }
        reference_rates.push_back(static_cast<double>(count) /
                                  std::max(elapsed.count(), 1.0e-9));
    }

    return BenchmarkResults{median(std::move(full_refresh_rates)),
                            median(std::move(production_rates)),
                            median(std::move(reference_rates)), count};
}

void emit(std::string_view record_type, std::string_view key,
          std::string_view value, std::string_view unit,
          std::string_view status, std::string_view details = {}) {
    std::cout << record_type << '\t' << key << '\t' << value << '\t' << unit
              << '\t' << status << '\t' << details << '\n';
}

std::string format(double value) {
    std::ostringstream output;
    output << std::fixed << std::setprecision(3) << value;
    return output.str();
}

std::string format_scale(float value) {
    std::ostringstream output;
    output << std::setprecision(std::numeric_limits<float>::max_digits10)
           << value;
    return output.str();
}

struct UciOutput {
    std::string protocol;
    std::string diagnostics;
};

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

UciOutput run_uci(uci::UciController& controller, std::string commands) {
    DelayedInput buffer(std::move(commands));
    std::istream input(&buffer);
    std::ostringstream protocol;
    std::ostringstream diagnostics;
    assert(controller.run(input, protocol, diagnostics) == 0);
    return UciOutput{protocol.str(), diagnostics.str()};
}

std::optional<int> last_cp_score(std::string_view protocol) {
    std::optional<int> result;
    std::istringstream input{std::string(protocol)};
    std::string line;
    while (std::getline(input, line)) {
        if (line.rfind("info ", 0) != 0) {
            continue;
        }
        std::istringstream tokens(line);
        std::string token;
        while (tokens >> token) {
            if (token == "cp") {
                int score = 0;
                if (tokens >> score) {
                    result = score;
                }
                break;
            }
        }
    }
    return result;
}

std::optional<std::string> last_bestmove(std::string_view protocol) {
    std::optional<std::string> result;
    std::istringstream input{std::string(protocol)};
    std::string line;
    while (std::getline(input, line)) {
        if (line.rfind("bestmove ", 0) == 0) {
            result = line.substr(9);
        }
    }
    return result;
}

void assert_transition_options(const std::filesystem::path& network) {
    const auto invalid = network.string() + ".missing";

    uci::UciController controller;
    const auto active = run_uci(
        controller,
        "setoption name NNUEFile value " + network.string() +
            "\nposition startpos\ngo depth 1\nquit\n");
    assert(last_cp_score(active.protocol) == -311);

    const auto rejected = run_uci(
        controller,
        "setoption name NNUEFile value " + invalid +
            "\nposition startpos\ngo depth 1\nquit\n");
    assert(controller.options().nnue_file == network.string());
    assert(rejected.diagnostics.find("invalid option") != std::string::npos);
    assert(last_cp_score(rejected.protocol) == -311);

    const auto classical = run_uci(
        controller,
        "setoption name NNUEFile value\nposition startpos\ngo depth 1\nquit\n");
    assert(controller.options().nnue_file.empty());
    assert(last_cp_score(classical.protocol).has_value());
    assert(*last_cp_score(classical.protocol) != -311);
}

void assert_book_independence(const std::filesystem::path& network) {
    const auto book_path = temporary_path(".book");
    write_file(book_path,
               "# chess-engine-book-v1\n"
               "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -; "
               "a2a3; 100\n");

    uci::UciController classical_baseline;
    const auto classical_no_book = run_uci(
        classical_baseline,
        "position startpos\ngo depth 1\nquit\n");
    const auto classical_baseline_move = last_bestmove(classical_no_book.protocol);
    assert(classical_baseline_move.has_value());
    assert(*classical_baseline_move != "a2a3");

    uci::UciController classical;
    const auto classical_book = run_uci(
        classical,
        "setoption name BookFile value " + book_path.string() +
            "\nsetoption name OwnBook value true\nposition startpos\n"
            "go depth 1\nquit\n");
    assert(last_bestmove(classical_book.protocol) == "a2a3");
    const auto classical_book_off = run_uci(
        classical,
        "setoption name OwnBook value false\nposition startpos\n"
        "go depth 1\nquit\n");
    const auto classical_off_move = last_bestmove(classical_book_off.protocol);
    assert(classical_off_move.has_value());
    assert(*classical_off_move == *classical_baseline_move);
    assert(*classical_off_move != "a2a3");

    uci::UciController nnue_baseline;
    const auto nnue_no_book = run_uci(
        nnue_baseline,
        "setoption name NNUEFile value " + network.string() +
            "\nsetoption name OwnBook value false\nposition startpos\n"
            "go depth 1\nquit\n");
    const auto nnue_baseline_move = last_bestmove(nnue_no_book.protocol);
    assert(nnue_baseline_move.has_value());
    assert(*nnue_baseline_move != "a2a3");

    uci::UciController nnue;
    const auto nnue_book = run_uci(
        nnue,
        "setoption name NNUEFile value " + network.string() +
            "\nsetoption name BookFile value " + book_path.string() +
            "\nsetoption name OwnBook value true\nposition startpos\n"
            "go depth 1\nquit\n");
    assert(last_bestmove(nnue_book.protocol) == "a2a3");

    const auto nnue_book_off = run_uci(
        nnue,
        "setoption name OwnBook value false\nposition startpos\n"
        "go depth 1\nquit\n");
    const auto nnue_off_move = last_bestmove(nnue_book_off.protocol);
    assert(nnue_off_move.has_value());
    assert(*nnue_off_move == *nnue_baseline_move);
    assert(*nnue_off_move != "a2a3");

    remove_file(book_path);
}

void assert_search_incremental_reference(
    const std::filesystem::path& network_path) {
    const auto network = std::make_shared<const nnue::NnueNetwork>(
        nnue::WeightFile::load_network(network_path));
    const eval::Evaluator evaluator(network);
    const auto position = chess::Position::startpos();
    search::SearchLimits limits;
    limits.depth = 3;

    search::SearchStorage incremental;
    incremental.set_position(position);
    incremental.set_evaluator(&evaluator);
    search::search(incremental, limits);

    search::SearchStorage reference;
    reference.set_position(position);
    reference.set_evaluator(&evaluator);
    search::nnue_test_access::SearchStorageAccess::set_nnue_rebuild_reference(
        reference, true);
    search::search(reference, limits);

    assert(incremental.result().score == reference.result().score);
    assert(incremental.result().best_move.from == reference.result().best_move.from);
    assert(incremental.result().best_move.to == reference.result().best_move.to);
}

std::string uci_square(chess::Square square) {
    return std::string{static_cast<char>('a' + square % 8),
                       static_cast<char>('1' + square / 8)};
}

std::string uci_move(const chess::Move& move) {
    std::string text = uci_square(move.from) + uci_square(move.to);
    switch (move.promotion) {
        case chess::PieceType::Knight: text += 'n'; break;
        case chess::PieceType::Bishop: text += 'b'; break;
        case chess::PieceType::Rook: text += 'r'; break;
        case chess::PieceType::Queen: text += 'q'; break;
        default: break;
    }
    return text;
}

std::vector<std::string> split(const std::string& text, char separator) {
    std::vector<std::string> parts;
    std::istringstream stream(text);
    std::string part;
    while (std::getline(stream, part, separator)) {
        parts.push_back(part);
    }
    return parts;
}

struct ScenarioSummary {
    std::size_t scenarios = 0;
    std::size_t plies = 0;
    std::size_t failures = 0;
    double max_float_drift = 0.0;
    double max_integer_drift = 0.0;
};

// Each scenario line is `FEN<TAB>uci moves<TAB>comma-separated expected scores`
// (one expected raw score per position from the root through the last ply,
// computed independently from the exported payload). The helper plays the
// moves with the production StateInfo accumulator path, requiring the
// incremental score to equal a full refresh exactly and the independent
// expectation within tolerance, then unwinds with restore() and checks the
// accumulator again at every ply and against a rebuild at the root.
ScenarioSummary run_scenarios(const nnue::NnueNetwork& network,
                              const std::filesystem::path& path,
                              double float_tolerance,
                              double integer_tolerance) {
    std::ifstream input(path);
    if (!input) {
        throw std::runtime_error("unable to open scenarios '" + path.string() + "'");
    }
    ScenarioSummary summary;
    std::string line;
    std::size_t last_failed = 0;
    const auto fail = [&](std::size_t number, const std::string& why) {
        ++summary.failures;
        if (last_failed == number) {
            return;  // one record per scenario key
        }
        last_failed = number;
        emit("case", "scenario-" + std::to_string(number), "0", "bool", "fail", why);
    };
    while (std::getline(input, line)) {
        if (line.empty() || line.front() == '#') {
            continue;
        }
        const auto fields = split(line, '\t');
        if (fields.size() != 3U) {
            throw std::runtime_error("malformed scenario line");
        }
        ++summary.scenarios;
        const auto number = summary.scenarios;
        const auto parsed = chess::parse_fen(fields[0]);
        if (!std::holds_alternative<chess::Position>(parsed)) {
            throw std::runtime_error("scenario has an invalid FEN");
        }
        auto position = std::get<chess::Position>(parsed);
        const auto moves = split(fields[1], ' ');
        std::vector<double> expected;
        for (const auto& item : split(fields[2], ',')) {
            expected.push_back(std::stod(item));
        }
        if (expected.size() != moves.size() + 1U) {
            throw std::runtime_error("scenario score count does not match its moves");
        }
        nnue::Accumulator accumulator(network);
        accumulator.rebuild(position);
        std::vector<nnue::Score> scores;
        std::vector<chess::Move> played;
        std::vector<chess::StateInfo> states(moves.size());
        bool ok = true;
        const auto check_ply = [&](std::size_t ply) {
            const auto incremental = network.evaluate(accumulator, position.side_to_move());
            const auto refresh = network.evaluate(position);
            const auto float_score = static_cast<double>(network.evaluate_float(position));
            const auto integer_drift = std::abs(static_cast<double>(incremental) - expected[ply]);
            const auto float_drift = std::abs(float_score - expected[ply]);
            summary.max_integer_drift = std::max(summary.max_integer_drift, integer_drift);
            summary.max_float_drift = std::max(summary.max_float_drift, float_drift);
            ++summary.plies;
            if (incremental != refresh) {
                fail(number, "incremental score differs from refresh at ply " + std::to_string(ply));
                ok = false;
            }
            if (integer_drift > integer_tolerance || float_drift > float_tolerance) {
                fail(number, "score differs from independent expectation at ply " + std::to_string(ply));
                ok = false;
            }
            return incremental;
        };
        scores.push_back(check_ply(0));
        for (std::size_t ply = 0; ply < moves.size() && ok; ++ply) {
            const auto legal = chess::generate_legal_moves(position);
            const chess::Move* chosen = nullptr;
            for (std::uint16_t index = 0; index < legal.size; ++index) {
                if (uci_move(legal.moves[index]) == moves[ply]) {
                    chosen = &legal.moves[index];
                }
            }
            if (chosen == nullptr) {
                fail(number, "illegal scenario move " + moves[ply]);
                ok = false;
                break;
            }
            played.push_back(*chosen);
            chess::make_move(position, *chosen, states[ply]);
            accumulator.update(position, *chosen, states[ply]);
            scores.push_back(check_ply(ply + 1U));
            if (!accumulator.equals_rebuild(position)) {
                fail(number, "accumulator differs from rebuild after " + moves[ply]);
                ok = false;
            }
        }
        for (std::size_t index = played.size(); ok && index > 0; --index) {
            chess::unmake_move(position, played[index - 1U], states[index - 1U]);
            accumulator.restore(position, played[index - 1U], states[index - 1U]);
            if (network.evaluate(accumulator, position.side_to_move()) != scores[index - 1U] ||
                !accumulator.equals_rebuild(position)) {
                fail(number, "restore differs from the earlier ply " + std::to_string(index - 1U));
                ok = false;
            }
        }
        if (ok) {
            emit("case", "scenario-" + std::to_string(number), "1", "bool", "pass",
                 "plies=" + std::to_string(moves.size()));
        }
    }
    return summary;
}

CommandLine parse_command_line(int argc, char** argv) {
    CommandLine result;
    for (int index = 1; index < argc; ++index) {
        const std::string_view argument(argv[index]);
        if (argument == "--help") {
            std::cout << "usage: nnue_transition_test [NETWORK] [--seed N] [--scenarios FILE FLOAT_TOL INT_TOL [--scenarios-only]]\n";
            std::exit(0);
        }
        if (argument == "--seed") {
            assert(index + 1 < argc);
            result.seed = std::stoull(argv[++index]);
            continue;
        }
        if (argument == "--scenarios-only") {
            result.scenarios_only = true;
            continue;
        }
        if (argument == "--scenarios") {
            assert(index + 3 < argc);
            result.scenarios = argv[++index];
            result.scenario_float_tolerance = std::stod(argv[++index]);
            result.scenario_integer_tolerance = std::stod(argv[++index]);
            continue;
        }
        if (!result.has_network) {
            result.network = argument;
            result.has_network = true;
            continue;
        }
        assert(false);
    }
    return result;
}

std::string build_type() {
    return std::string(chess::build_info::type);
}

std::string compiler() {
#if defined(__clang__)
    return "clang " + std::string(__clang_version__);
#elif defined(__GNUC__)
    return "gcc " + std::string(__VERSION__);
#elif defined(_MSC_VER)
    return "msvc " + std::to_string(_MSC_VER);
#else
    return "unknown";
#endif
}

}  // namespace

int main(int argc, char** argv) {
    const auto command_line = parse_command_line(argc, argv);
    const auto network_path = command_line.has_network
                                  ? command_line.network
                                  : write_constant_network();
    const bool remove_network = !command_line.has_network;
    const auto acceptance_network = write_constant_network();

    try {
        const auto metadata = nnue::WeightFile::inspect(network_path);
        const auto load_started = Clock::now();
        const auto network = nnue::WeightFile::load_network(network_path);
        const auto load_elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(
            Clock::now() - load_started);
        const auto sequences = make_sequences(command_line.seed);
        // --scenarios-only skips the benchmark and acceptance suites so
        // sensitivity checks on corrupted networks stay cheap.
        const bool full = !command_line.scenarios_only;
        BenchmarkResults benchmark_results;
        if (full) {
            benchmark_results = benchmark(network, sequences);
        }

        std::cout << "record_type\tkey\tvalue\tunit\tstatus\tdetails\n";
        emit("metadata", "network_path", network_path.string(), "path", "pass");
        emit("metadata", "output_buckets",
             std::to_string(metadata.output_buckets), "buckets", "pass");
        emit("metadata", "file_size_bytes",
             std::to_string(std::filesystem::file_size(network_path)), "bytes",
             "pass");
        emit("metadata", "network_load_ns",
             std::to_string(load_elapsed.count()), "ns", "pass");
        emit("metadata", "feature_layout_id",
             std::to_string(metadata.feature_layout_id), "id", "pass");
        emit("metadata", "transformer_scale",
             format_scale(metadata.scales.transformer),
             "scale", "pass");
        emit("metadata", "dense_scale", format_scale(metadata.scales.dense),
             "scale", "pass");
        emit("metadata", "output_scale", format_scale(metadata.output_scale),
             "scale", "pass");
        emit("metadata", "seed", std::to_string(command_line.seed), "seed",
             "pass");
        emit("metadata", "build_type", build_type(), "build", "pass");
        emit("metadata", "build_identity",
             std::string(chess::build_info::identity), "sha256", "pass");
        emit("metadata", "compiler", compiler(), "compiler", "pass");
        emit("metadata", "helper", "nnue_transition_test", "id", "pass");
        emit("metadata", "runtime_sources",
             chess::parity_build_info::runtime_sources, "path:sha256;",
             "pass");
        emit("metadata", "helper_source_sha256",
             chess::parity_build_info::transition_source_sha256, "sha256",
             "pass");
        if (full) {
            emit("benchmark", "full_refresh_median_eval_per_second",
                 format(benchmark_results.full_refresh_evaluations_per_second),
                 "eval/s", "pass",
                 "median of five rounds; rebuilds both accumulators");
            emit("benchmark", "production_stateinfo_median_eval_per_second",
                 format(benchmark_results.production_stateinfo_evaluations_per_second),
                 "eval/s", "pass",
                 "StateInfo make/update/evaluate/unmake/restore production lifecycle");
            emit("benchmark", "reference_feature_diff_median_eval_per_second",
                 format(benchmark_results.reference_feature_diff_evaluations_per_second),
                 "eval/s", "pass",
                 "legacy update(before, move, after) reference overload");
            emit("benchmark", "evaluation_count",
                 std::to_string(benchmark_results.evaluation_count), "evaluations",
                 "pass");
            emit("benchmark", "production_stateinfo_speedup",
                 format(benchmark_results.production_stateinfo_evaluations_per_second /
                        benchmark_results.full_refresh_evaluations_per_second),
                 "ratio", "pass");

            assert_transition_options(acceptance_network);
            emit("acceptance", "invalid_candidate_preserves_active", "1", "bool",
                 "pass");
            emit("acceptance", "empty_nnue_restores_classical", "1", "bool",
                 "pass");
            assert_book_independence(acceptance_network);
            emit("acceptance", "book_selection_independent_of_nnue", "1", "bool",
                 "pass");
            assert_search_incremental_reference(network_path);
            emit("acceptance", "candidate_search_rebuild_parity", "1", "bool",
                 "pass", "network=" + network_path.string() +
                             ";normal search matches set_nnue_rebuild_reference(true)");
            assert_search_incremental_reference(acceptance_network);
            emit("acceptance", "search_integrated_incremental", "1", "bool", "pass",
                 "normal search matches set_nnue_rebuild_reference(true)");
        }
        if (!command_line.scenarios.empty()) {
            const auto summary = run_scenarios(
                network, command_line.scenarios,
                command_line.scenario_float_tolerance,
                command_line.scenario_integer_tolerance);
            const bool passed = summary.failures == 0U && summary.plies > 0U;
            emit("measurement", "scenario_count",
                 std::to_string(summary.scenarios), "scenarios", "pass");
            emit("measurement", "scenario_ply_count",
                 std::to_string(summary.plies), "positions", "pass");
            emit("measurement", "scenario_max_float_drift",
                 format(summary.max_float_drift), "runtime_units", "pass");
            emit("measurement", "scenario_max_integer_drift",
                 format(summary.max_integer_drift), "runtime_units", "pass");
            emit("acceptance", "scenario_incremental_parity",
                 passed ? "1" : "0", "bool", passed ? "pass" : "fail");
            if (!passed) {
                throw std::runtime_error("scenario incremental parity failed");
            }
        }
    } catch (const std::exception& exception) {
        std::cerr << exception.what() << '\n';
        if (remove_network) {
            remove_file(network_path);
        }
        remove_file(acceptance_network);
        return 1;
    }

    if (remove_network) {
        remove_file(network_path);
    }
    remove_file(acceptance_network);
    return 0;
}
