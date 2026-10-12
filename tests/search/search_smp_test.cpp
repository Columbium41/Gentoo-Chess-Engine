// Lazy SMP through SearchController: legality, mate scores, stop latency,
// repeated go/stop, thread-count changes, node limits, and NNUE (real network
// when available, and a session that fails mid-search). Run under TSAN too.
#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <variant>
#include <vector>

#include "chess/fen.hpp"
#include "chess/movegen.hpp"
#include "eval/evaluator.hpp"
#include "nnue/nnue.hpp"
#include "nnue/weight_file.hpp"
#include "search/search.hpp"

namespace {

using Clock = std::chrono::steady_clock;
using std::chrono::milliseconds;

chess::Position position_from_fen(const std::string& fen) {
    const auto parsed = chess::parse_fen(fen);
    assert(std::holds_alternative<chess::Position>(parsed));
    return std::get<chess::Position>(parsed);
}

bool same_move(const chess::Move& lhs, const chess::Move& rhs) {
    return lhs.from == rhs.from && lhs.to == rhs.to &&
           lhs.promotion == rhs.promotion && lhs.flag == rhs.flag;
}

bool is_legal_root_move(const chess::Position& position, chess::Move move) {
    const auto moves = chess::generate_legal_moves(position);
    for (std::uint16_t index = 0; index < moves.size; ++index) {
        if (same_move(moves.moves[index], move)) {
            return true;
        }
    }
    return false;
}

// A legal PV starting with the best move.
bool is_legal_pv(const chess::Position& root,
                 const search::SearchResult& result) {
    if (result.principal_variation.empty() ||
        !same_move(result.principal_variation.front(), result.best_move)) {
        return false;
    }
    auto position = root.copy_without_history();
    for (const auto move : result.principal_variation) {
        if (!is_legal_root_move(position, move)) {
            return false;
        }
        chess::StateInfo state;
        chess::make_move(position, move, state);
    }
    return true;
}

struct BenchPosition {
    chess::Position position;
    int depth = 0;
};

std::vector<BenchPosition> bench_positions() {
    std::ifstream input(BENCH_POSITIONS_PATH);
    assert(input);
    std::vector<BenchPosition> positions;
    std::string line;
    while (std::getline(input, line)) {
        if (line.empty() || line[0] == '#') {
            continue;
        }
        const auto fen = line.substr(0, line.find(';'));
        const auto depth_at = line.find("depth ");
        assert(depth_at != std::string::npos);
        positions.push_back(
            {position_from_fen(fen), std::stoi(line.substr(depth_at + 6))});
    }
    assert(!positions.empty());
    return positions;
}

// Collects completions; read only after wait() (join orders the accesses).
struct Reports {
    std::vector<search::SearchResult> results;
    Clock::time_point completed_at{};

    std::function<void(const search::SearchResult&)> callback() {
        return [this](const search::SearchResult& result) {
            results.push_back(result);
            completed_at = Clock::now();
        };
    }
};

search::SearchLimits depth_limits(int depth) {
    search::SearchLimits limits;
    limits.depth = depth;
    return limits;
}

search::SearchLimits infinite_limits() {
    search::SearchLimits limits;
    limits.infinite = true;
    return limits;
}

const char* kMiddlegame =
    "r1bq1rk1/pp3ppp/2n1pn2/3p4/3P4/2PBPN2/PP3PPP/R1BQ1RK1 w - - 0 1";

void check_bench_positions(std::size_t threads) {
    Reports reports;
    search::SearchController controller(reports.callback());
    controller.set_threads(threads);
    assert(controller.threads() == threads);
    const auto positions = bench_positions();
    for (const auto& bench : positions) {
        controller.start(bench.position, depth_limits(bench.depth));
        controller.wait();
        const auto& result = reports.results.back();
        assert(result.depth == bench.depth);
        assert(is_legal_root_move(bench.position, result.best_move));
        assert(is_legal_pv(bench.position, result));
        assert(result.nodes > 0U);
    }
    // A timed search reports the main thread's completed depth.
    search::SearchLimits timed;
    timed.move_time = milliseconds(100);
    controller.start(positions.front().position, timed);
    controller.wait();
    assert(reports.results.size() == positions.size() + 1U);
    assert(reports.results.back().depth >= 1);
    assert(is_legal_root_move(positions.front().position,
                              reports.results.back().best_move));
}

void check_forced_mate(std::size_t threads) {
    // Mate in two: score kMateScore - 3 from the side to move.
    const auto mate = position_from_fen("7k/4p3/6K1/8/8/8/8/4Q3 w - - 0 1");
    Reports reports;
    search::SearchController controller(reports.callback());
    controller.set_threads(threads);
    for (const int depth : {3, 5}) {
        controller.start(mate, depth_limits(depth));
        controller.wait();
        const auto& result = reports.results.back();
        assert(result.score == eval::kMateScore - 3);
        assert(is_legal_root_move(mate, result.best_move));
        assert(is_legal_pv(mate, result));
    }
}

// Returns the worst stop latency (request_stop to completion) seen.
std::chrono::microseconds check_stop_latency(std::size_t threads,
                                const eval::Evaluator* evaluator) {
    const auto root = position_from_fen(kMiddlegame);
    Reports reports;
    search::SearchController controller(reports.callback());
    controller.set_evaluator(evaluator);
    controller.set_threads(threads);
    auto worst = Clock::duration::zero();
    for (int run = 0; run < 3; ++run) {
        controller.start(root, infinite_limits());
        std::this_thread::sleep_for(milliseconds(150));
        assert(controller.searching());
        const auto requested = Clock::now();
        controller.request_stop();
        controller.wait();
        assert(!controller.searching());
        assert(reports.results.size() == static_cast<std::size_t>(run + 1));
        worst = std::max(worst, reports.completed_at - requested);
        assert(is_legal_root_move(root, reports.results.back().best_move));
    }
    const auto latency =
        std::chrono::duration_cast<std::chrono::microseconds>(worst);
    assert(latency < milliseconds(100));
    return latency;
}

void check_repeated_go_stop(std::size_t threads) {
    const auto root = position_from_fen(kMiddlegame);
    Reports reports;
    search::SearchController controller(reports.callback());
    controller.set_threads(threads);
    for (int cycle = 0; cycle < 50; ++cycle) {
        controller.start(root, infinite_limits());
        if (cycle % 3 == 1) {
            std::this_thread::sleep_for(milliseconds(cycle % 7));
        }
        if (cycle % 5 == 4) {
            // A new search replaces a running one (it stops and joins first).
            controller.start(root, depth_limits(2));
        } else {
            controller.request_stop();
        }
        controller.wait();
        assert(!controller.searching());
    }
    // 50 searches plus one per replaced search.
    assert(reports.results.size() == 60U);
    for (const auto& result : reports.results) {
        assert(is_legal_root_move(root, result.best_move));
    }
}

void check_thread_changes() {
    const auto root = position_from_fen(kMiddlegame);
    Reports reports;
    search::SearchController controller(reports.callback());
    controller.set_threads(4);
    controller.start(root, infinite_limits());
    std::this_thread::sleep_for(milliseconds(20));
    // Changing the thread count stops and joins the running search first.
    controller.set_threads(2);
    assert(!controller.searching());
    assert(reports.results.size() == 1U);
    std::size_t expected = 1;
    for (const std::size_t threads : {2U, 1U, 8U, 3U, 1U, 4U}) {
        controller.set_threads(threads);
        assert(controller.threads() == threads);
        controller.start(root, depth_limits(4));
        controller.wait();
        ++expected;
        assert(reports.results.size() == expected);
        assert(reports.results.back().depth == 4);
        assert(is_legal_root_move(root, reports.results.back().best_move));
    }
    controller.set_threads(0);
    assert(controller.threads() == 1U);
    controller.set_threads(1000);
    assert(controller.threads() == search::kMaxSearchThreads);
    controller.set_threads(2);
    // Hash and new-game changes also join first; the controller is then
    // destroyed while a search runs.
    controller.start(root, infinite_limits());
    controller.set_hash_size(8);
    controller.start(root, infinite_limits());
    controller.new_game();
    controller.start(root, infinite_limits());
    std::this_thread::sleep_for(milliseconds(10));
}

void check_node_limit(std::size_t threads) {
    const auto root = chess::Position::startpos();
    Reports reports;
    search::SearchController controller(reports.callback());
    controller.set_threads(threads);
    constexpr std::uint64_t kLimit = 100000;
    search::SearchLimits limits;
    limits.nodes = kLimit;
    for (int run = 0; run < 3; ++run) {
        controller.start(root, limits);
        controller.wait();
        const auto& result = reports.results.back();
        // Every thread flushes in batches of 1024; the main thread stops on
        // the approximate total, then helpers stop at their next node.
        assert(result.nodes >= kLimit);
        assert(result.nodes <= kLimit + threads * 4096U);
        assert(is_legal_root_move(root, result.best_move));
    }
}

nnue::NetworkParameters fixed_parameters() {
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
    for (std::size_t feature = 0; feature < parameters.feature_count;
         ++feature) {
        parameters.white_transformer[feature * parameters.accumulator_size] =
            static_cast<float>((feature % 7U) + 1U) * 0.001F;
        parameters.black_transformer[feature * parameters.accumulator_size] =
            static_cast<float>((feature % 5U) + 1U) * 0.001F;
    }
    parameters.linear1.assign(
        parameters.hidden_size * parameters.accumulator_size * 2U, 0.0F);
    parameters.linear1[0] = 1.0F;
    parameters.linear1[parameters.accumulator_size * 3U] = 1.0F;
    parameters.linear1_bias.assign(parameters.hidden_size, 0.0F);
    parameters.linear2 = {1.0F, 0.0F, 0.0F, 1.0F};
    parameters.linear2_bias.assign(parameters.hidden_size, 0.0F);
    parameters.output = {1.0F, -1.0F};
    return parameters;
}

// Overflows during inference only when a queen is on the board.
nnue::NetworkParameters queen_failure_parameters() {
    auto parameters = fixed_parameters();
    const auto width = parameters.accumulator_size;
    for (chess::Square king = 0; king < 64U; ++king) {
        for (int relative = 0; relative < 2; ++relative) {
            for (chess::Square square = 0; square < 64U; ++square) {
                const auto index = nnue::feature_index(
                    king, relative, chess::PieceType::Queen, square);
                parameters.white_transformer[index * width + 3U] = 1.0F;
                parameters.black_transformer[index * width + 3U] = 1.0F;
            }
        }
    }
    std::fill(parameters.linear1.begin(),
              parameters.linear1.begin() +
                  static_cast<std::ptrdiff_t>(width * 2U),
              0.0F);
    parameters.linear1[3] = 1.0F;
    parameters.linear1[width + 3U] = 1.0F;
    parameters.output = {std::numeric_limits<float>::max(), -1.0F};
    return parameters;
}

std::shared_ptr<const nnue::NnueNetwork> test_network(bool& real) {
    const std::filesystem::path path = SMP_TEST_NNUE_FILE;
    real = !path.empty() && std::filesystem::exists(path);
    if (real) {
        return std::make_shared<const nnue::NnueNetwork>(
            nnue::WeightFile::load_network(path));
    }
    return std::make_shared<const nnue::NnueNetwork>(
        nnue::NnueNetwork::from_parameters(fixed_parameters()));
}

std::chrono::microseconds check_nnue(const eval::Evaluator& evaluator) {
    const auto root = position_from_fen(kMiddlegame);
    Reports reports;
    search::SearchController controller(reports.callback());
    controller.set_evaluator(&evaluator);
    controller.set_threads(4);
    controller.start(root, depth_limits(5));
    controller.wait();
    assert(reports.results.back().depth == 5);
    assert(is_legal_pv(root, reports.results.back()));
    search::SearchLimits nodes;
    nodes.nodes = 20000;
    controller.start(root, nodes);
    controller.wait();
    assert(reports.results.back().nodes >= 20000U);
    assert(is_legal_root_move(root, reports.results.back().best_move));
    assert(!evaluator.nnue_failed());
    return check_stop_latency(4, &evaluator);
}

// A session failing mid-search with helpers running: the search completes
// with a legal move, and the shared TT is cleared after the join, so a later
// search matches a fresh classical search exactly.
void check_nnue_failure() {
    const auto network = std::make_shared<const nnue::NnueNetwork>(
        nnue::NnueNetwork::from_parameters(queen_failure_parameters()));
    eval::Evaluator evaluator(network);
    const auto quiet = position_from_fen("4k3/p7/8/8/8/8/P7/4K3 w - - 0 1");
    const auto promotion =
        position_from_fen("4k3/P7/8/8/8/8/7p/4K3 w - - 0 1");
    Reports reports;
    search::SearchController controller(reports.callback());
    controller.set_evaluator(&evaluator);
    controller.set_threads(4);
    // Prime the shared table with healthy NNUE-contract entries.
    controller.start(quiet, depth_limits(5));
    controller.wait();
    assert(!evaluator.nnue_failed());
    controller.start(promotion, depth_limits(5));
    controller.wait();
    assert(evaluator.nnue_failed());
    assert(!evaluator.failure_reason().empty());
    assert(reports.results.back().depth == 5);
    assert(is_legal_root_move(promotion, reports.results.back().best_move));

    const eval::Evaluator classical;
    search::SearchStorage reference;
    reference.set_position(quiet);
    reference.set_evaluator(&classical);
    search::search(reference, depth_limits(3));
    controller.set_threads(1);
    controller.start(quiet, depth_limits(3));
    controller.wait();
    const auto& reused = reports.results.back();
    assert(reused.score == reference.result().score);
    assert(same_move(reused.best_move, reference.result().best_move));
    assert(reused.nodes == reference.result().nodes);
}

}  // namespace

int main() {
    for (const std::size_t threads : {1U, 2U, 4U}) {
        check_bench_positions(threads);
        check_forced_mate(threads);
        const auto latency = check_stop_latency(threads, nullptr);
        std::cout << "classical threads " << threads << " stop latency "
                  << latency.count() << " us\n";
        check_repeated_go_stop(threads);
        if (threads > 1U) {
            check_node_limit(threads);
        }
    }
    check_thread_changes();
    check_nnue_failure();

    bool real = false;
    const eval::Evaluator evaluator(test_network(real));
    const auto latency = check_nnue(evaluator);
    std::cout << (real ? "real" : "synthetic") << " NNUE threads 4 stop latency "
              << latency.count() << " us\n";
    std::cout << "PASS: search_smp\n";
}
