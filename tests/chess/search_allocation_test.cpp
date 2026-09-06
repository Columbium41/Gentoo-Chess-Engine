#include <cassert>
#include <cstddef>
#include <cstdlib>
#include <new>
#include <utility>

#include "chess/movegen.hpp"
#include "chess/position.hpp"
#include "eval/evaluator.hpp"
#include "search/search.hpp"

namespace {

bool track_allocations = false;
std::size_t allocation_count = 0;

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
}
