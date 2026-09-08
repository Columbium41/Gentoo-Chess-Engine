#include <cassert>
#include <cstddef>
#include <cstdlib>
#include <new>
#include <thread>
#include <utility>

#include "chess/movegen.hpp"
#include "chess/position.hpp"
#include "eval/evaluator.hpp"
#include "search/search.hpp"

namespace {

// New workers start tracking immediately; the owning thread disables tracking
// around setup. This also checks SearchController's actual worker entry path.
thread_local bool track_allocations = true;
thread_local std::size_t allocation_count = 0;

}  // namespace

void* operator new(std::size_t size) {
    auto* memory = std::malloc(size == 0U ? 1U : size);
    if (memory == nullptr) {
        throw std::bad_alloc{};
    }
    if (track_allocations) {
        ++allocation_count;
    }
    return memory;
}

void* operator new[](std::size_t size) {
    return ::operator new(size);
}

void operator delete(void* memory) noexcept {
    std::free(memory);
}

void operator delete[](void* memory) noexcept {
    ::operator delete(memory);
}

void operator delete(void* memory, std::size_t) noexcept {
    ::operator delete(memory);
}

void operator delete[](void* memory, std::size_t) noexcept {
    ::operator delete(memory);
}

int main() {
    track_allocations = false;
    auto position = chess::Position::startpos();
    const auto history_size = position.history().size();
    position.reserve_history(256);
    assert(position.history().size() == history_size);
    (void)chess::generate_legal_moves(position);
    (void)eval::evaluate_classical(position);

    allocation_count = 0;
    track_allocations = true;
    const auto moves = chess::generate_legal_moves(position);
    const auto score = eval::evaluate_classical(position);
    track_allocations = false;

    assert(moves.size == 20U);
    assert(score == 0);
    assert(allocation_count == 0U);

    auto search_position = chess::Position::empty();
    search_position.set_piece(chess::make_square(4, 0),
                              chess::Piece::WhiteKing);
    search_position.set_piece(chess::make_square(4, 7),
                              chess::Piece::BlackKing);
    search_position.rebuild_key();
    search_position.reserve_history(128);
    auto search_limits = search::SearchLimits{};
    search_limits.nodes = 2;

    allocation_count = 0;
    track_allocations = true;
    const auto search_result =
        search::search(std::move(search_position), search_limits);
    track_allocations = false;

    assert(search_result.nodes <= 2U);
    assert(search_result.principal_variation.empty());
    assert(allocation_count == 0U);

    auto controller_position = chess::Position::startpos();
    search::SearchStorage controller_storage;
    controller_storage.set_position(controller_position);
    auto controller_limits = search::SearchLimits{};
    controller_limits.depth = 1;

    allocation_count = 0;
    track_allocations = true;
    search::search(controller_storage, controller_limits);
    track_allocations = false;

    const auto& controller_result = controller_storage.result();
    assert(controller_result.depth == 1);
    assert(!controller_result.principal_variation.empty());
    assert(allocation_count == 0U);

    // Thread creation and root copying are setup. The prepared worker search,
    // including a completed PV, must still allocate nothing on repeated runs.
    std::atomic<bool> stop{false};
    controller_limits.stop = &stop;
    std::jthread worker([&] {
        for (int iteration = 0; iteration < 2; ++iteration) {
            allocation_count = 0;
            track_allocations = true;
            search::search(controller_storage, controller_limits);
            track_allocations = false;
            assert(allocation_count == 0U);
            assert(controller_storage.result().depth == 1);
            assert(!controller_storage.result().principal_variation.empty());
        }
    });
    worker.join();

    int reports = 0;
    search::SearchController controller([&](const search::SearchResult& result) {
        track_allocations = false;
        assert(allocation_count == 0U);
        assert(result.depth == 1);
        assert(!result.principal_variation.empty());
        ++reports;
    });
    for (int iteration = 0; iteration < 2; ++iteration) {
        controller.start(controller_position, controller_limits);
        controller.wait();
    }
    assert(reports == 2);
}
