#include <atomic>
#include <cassert>
#include <chrono>
#include <future>
#include <thread>
#include <type_traits>
#include <variant>

#include "chess/fen.hpp"
#include "chess/movegen.hpp"
#include "search/search.hpp"

int main() {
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
