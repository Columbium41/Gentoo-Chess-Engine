#include <atomic>
#include <cassert>
#include <cstddef>
#include <cstdlib>
#include <new>
#include <thread>
#include <utility>
#include <vector>

#include "chess/movegen.hpp"
#include "chess/position.hpp"
#include "eval/evaluator.hpp"
#include "nnue/nnue.hpp"
#include "search/search.hpp"

namespace {

// New workers start tracking immediately; the owning thread disables tracking
// around setup. This also checks SearchController's actual worker entry path.
thread_local bool track_allocations = true;
thread_local std::size_t allocation_count = 0;
// Tracked allocations on every thread (Lazy SMP helpers report nothing).
std::atomic<std::size_t> tracked_allocations{0};

std::shared_ptr<const nnue::NnueNetwork> fixed_nnue_network(
    std::size_t width = 1U, std::size_t hidden = 1U, bool integer = false) {
    nnue::NetworkParameters parameters;
    if (integer) {
        // Zero weights lie on any int16 grid: integer inference.
        parameters.transformer_scale = 1.0e-4F;
        parameters.dense_scale = 1.0e-4F;
    }
    parameters.accumulator_size = width;
    parameters.hidden_size = hidden;
    parameters.white_bias.assign(width, 0.0F);
    parameters.black_bias.assign(width, 0.0F);
    parameters.white_transformer.assign(parameters.feature_count * width, 0.0F);
    parameters.black_transformer.assign(parameters.feature_count * width, 0.0F);
    parameters.linear1.assign(2U * width * hidden, 0.0F);
    parameters.linear1_bias.assign(hidden, 0.0F);
    parameters.linear2.assign(hidden * hidden, 0.0F);
    parameters.linear2_bias.assign(hidden, 0.0F);
    parameters.output.assign(hidden, 0.0F);
    parameters.output_bias = 37.0F;
    auto network = std::make_shared<const nnue::NnueNetwork>(
        nnue::NnueNetwork::from_parameters(std::move(parameters)));
    assert(network->uses_integer_inference() == integer);
    return network;
}

}  // namespace

void* operator new(std::size_t size) {
    auto* memory = std::malloc(size == 0U ? 1U : size);
    if (memory == nullptr) {
        throw std::bad_alloc{};
    }
    if (track_allocations) {
        ++allocation_count;
        tracked_allocations.fetch_add(1U, std::memory_order_relaxed);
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

    const eval::Evaluator nnue_evaluator(fixed_nnue_network());
    search::SearchStorage nnue_storage;
    nnue_storage.set_position(controller_position);
    nnue_storage.set_evaluator(&nnue_evaluator);
    for (int iteration = 0; iteration < 2; ++iteration) {
        allocation_count = 0;
        track_allocations = true;
        search::search(nnue_storage, controller_limits);
        track_allocations = false;
        assert(allocation_count == 0U);
        assert(nnue_storage.result().depth == 1);
    }

    int nnue_reports = 0;
    search::SearchController nnue_controller(
        [&](const search::SearchResult& result) {
            track_allocations = false;
            assert(allocation_count == 0U);
            assert(result.depth == 1);
            ++nnue_reports;
        });
    nnue_controller.set_evaluator(&nnue_evaluator);
    for (int iteration = 0; iteration < 2; ++iteration) {
        nnue_controller.start(controller_position, controller_limits);
        nnue_controller.wait();
    }
    assert(nnue_reports == 2);

    // The widest supported network (512 accumulator) searches from the same
    // preallocated snapshot stack, sized for its width at setup; so do
    // integer-inference networks (int32 snapshots) at 256 and 512.
    for (const auto& [width, integer] :
         {std::pair{nnue::kMaxAccumulatorSize, false},
          std::pair{nnue::kDefaultAccumulatorSize, true},
          std::pair{nnue::kMaxAccumulatorSize, true}}) {
        const eval::Evaluator wide_evaluator(
            fixed_nnue_network(width, nnue::kHiddenSize, integer));
        search::SearchStorage wide_storage;
        wide_storage.set_position(controller_position);
        wide_storage.set_evaluator(&wide_evaluator);
        auto wide_limits = controller_limits;
        wide_limits.depth = 4;
        for (int iteration = 0; iteration < 2; ++iteration) {
            allocation_count = 0;
            track_allocations = true;
            search::search(wide_storage, wide_limits);
            track_allocations = false;
            assert(allocation_count == 0U);
            assert(wide_storage.result().depth == 4);
            assert(!wide_storage.result().principal_variation.empty());
        }
    }

    // Lazy SMP: helper data is allocated by set_threads and threads are
    // started on the owning thread, so neither the main worker nor any
    // helper allocates during the search.
    const eval::Evaluator integer_evaluator(fixed_nnue_network(
        nnue::kDefaultAccumulatorSize, nnue::kHiddenSize, true));
    for (const auto& [threads, smp_evaluator] :
         {std::pair{std::size_t{2}, &nnue_evaluator},
          std::pair{std::size_t{4}, &nnue_evaluator},
          std::pair{std::size_t{2}, &integer_evaluator}}) {
        int smp_reports = 0;
        search::SearchController smp_controller(
            [&](const search::SearchResult& result) {
                track_allocations = false;
                assert(allocation_count == 0U);
                assert(result.depth == 3);
                assert(!result.principal_variation.empty());
                ++smp_reports;
            });
        smp_controller.set_evaluator(smp_evaluator);
        smp_controller.set_threads(threads);
        auto smp_limits = controller_limits;
        smp_limits.depth = 3;
        for (int iteration = 0; iteration < 2; ++iteration) {
            tracked_allocations.store(0U);
            smp_controller.start(controller_position, smp_limits);
            smp_controller.wait();
            assert(tracked_allocations.load() == 0U);
        }
        assert(smp_reports == 2);
    }
}
