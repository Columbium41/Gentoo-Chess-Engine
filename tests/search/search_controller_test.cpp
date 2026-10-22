#include <atomic>
#include <cassert>
#include <chrono>
#include <future>
#include <thread>
#include <type_traits>
#include <variant>
#include <vector>

#include "chess/fen.hpp"
#include "chess/movegen.hpp"
#include "search/search.hpp"

namespace {

long long history_magnitude(const search::ButterflyHistory& history) {
    long long total = 0;
    for (const auto& side : history.table) {
        for (const auto& from : side) {
            for (const auto entry : from) {
                assert(entry >= -search::kHistoryMax &&
                       entry <= search::kHistoryMax);
                total += entry < 0 ? -entry : entry;
            }
        }
    }
    return total;
}

// Quiet-move history persists across `go` (halved first when aging is on)
// and is cleared by new_game (ucinewgame), with one or several threads.
void test_history_persistence() {
    const auto start = chess::Position::startpos();
    for (const std::size_t threads : {std::size_t{1}, std::size_t{2}}) {
        search::SearchController controller;
        controller.set_threads(threads);
        assert(history_magnitude(controller.history()) == 0);
        search::SearchLimits deep;
        deep.depth = 4;
        controller.start(start, deep);
        controller.wait();
        const auto after_first = controller.history();
        assert(history_magnitude(after_first) > 0);

        // Depth 1 searches only quiescence below the root, so the main
        // table receives no updates and shows exactly the carried values.
        search::SearchLimits shallow;
        shallow.depth = 1;
        controller.start(start, shallow);
        controller.wait();
        auto expected = after_first;
        if constexpr (search::kHistoryAging) {
            expected.age();
        }
        assert(controller.history().table == expected.table);
        assert(history_magnitude(controller.history()) > 0);

        controller.new_game();
        assert(history_magnitude(controller.history()) == 0);

        // After ucinewgame the next search starts from an empty table, so
        // it reproduces the first search exactly (Threads 1 only: helpers
        // make the shared TT nondeterministic).
        controller.start(start, deep);
        controller.wait();
        if (threads == 1U) {
            assert(controller.history().table == after_first.table);
        }
    }
}

// Threads 1 stays deterministic for a fixed command sequence even though
// history now carries over between searches.
void test_history_deterministic_sequence() {
    const auto start = chess::Position::startpos();
    const auto other = std::get<chess::Position>(chess::parse_fen(
        "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3"));
    search::SearchLimits limits;
    limits.depth = 4;
    std::vector<search::SearchResult> runs[2];
    for (auto& results : runs) {
        search::SearchController controller(
            [&](const search::SearchResult& result) {
                results.push_back(result);
            });
        for (const auto& position : {start, other, start}) {
            controller.start(position, limits);
            controller.wait();
        }
    }
    assert(runs[0].size() == 3U && runs[1].size() == 3U);
    for (std::size_t index = 0; index < 3U; ++index) {
        assert(runs[0][index].nodes == runs[1][index].nodes);
        assert(runs[0][index].score == runs[1][index].score);
        assert(runs[0][index].best_move.from == runs[1][index].best_move.from);
        assert(runs[0][index].best_move.to == runs[1][index].best_move.to);
    }
}

}  // namespace

int main() {
    test_history_persistence();
    test_history_deterministic_sequence();
    static_assert(std::is_aggregate_v<search::SearchLimits>);
    auto position = chess::Position::startpos();
    const auto original_key = position.key();
    std::atomic<int> reports{0};
    search::SearchController controller([&](const search::SearchResult& result) {
        assert(result.best_move.from != result.best_move.to);
        ++reports;
    });
    assert(!controller.searching());
    controller.request_stop();
    controller.wait();
    search::SearchLimits infinite;
    infinite.infinite = true;
    controller.start(position, infinite);
    assert(controller.searching());
    position = chess::Position::empty(); // Worker must own the original root.
    controller.request_stop();
    controller.wait();
    assert(!controller.searching());
    assert(reports == 1);
    controller.request_stop();
    controller.wait();
    assert(reports == 1);

    position = chess::Position::startpos();
    search::SearchLimits bounded;
    bounded.depth = 1;
    controller.start(position, bounded);
    controller.wait();
    assert(!controller.searching());
    assert(reports == 2);
    assert(position.key() == original_key);
    controller.request_stop();
    controller.wait();
    assert(reports == 2);

    controller.start(position, infinite);
    controller.start(position, bounded);
    controller.wait();
    assert(reports == 4);
    {
        search::SearchController scoped([&](const search::SearchResult&) { ++reports; });
        scoped.start(position, infinite);
    }
    assert(reports == 5);

    // Pre-cancellation preserves a legal fallback; a live search also joins
    // after cancellation without waiting for its unbounded depth to finish.
    std::atomic<bool> stop{true};
    infinite.stop = &stop;
    search::SearchStorage storage;
    storage.set_position(position);
    search::search(storage, infinite);
    assert(storage.result().nodes == 0);
    assert(storage.result().best_move.from != storage.result().best_move.to);
    stop = false;
    std::jthread worker([&] { search::search(storage, infinite); });
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    stop = true;
    worker.join();
    assert(storage.result().best_move.from != storage.result().best_move.to);

    // An internally complete infinite search remains active until cancellation.
    const auto terminal = std::get<chess::Position>(
        chess::parse_fen("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1"));
    std::promise<void> completed;
    auto completion = completed.get_future();
    search::SearchController terminal_controller([&](const search::SearchResult& result) {
        assert(result.best_move.from == result.best_move.to);
        assert(result.nodes == 0);
        completed.set_value();
    });
    terminal_controller.start(terminal, infinite);
    assert(completion.wait_for(std::chrono::milliseconds(100)) ==
           std::future_status::timeout);
    assert(terminal_controller.searching());
    terminal_controller.request_stop();
    terminal_controller.wait();
    assert(completion.wait_for(std::chrono::milliseconds(0)) ==
           std::future_status::ready);
    assert(!terminal_controller.searching());
    terminal_controller.request_stop();
    terminal_controller.wait();
}
