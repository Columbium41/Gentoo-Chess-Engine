#include <cassert>
#include <cstddef>
#include <cstdlib>
#include <new>
#include <variant>

#include "chess/fen.hpp"
#include "chess/movegen.hpp"
#include "search/move_ordering.hpp"

namespace {

thread_local bool track_allocations = false;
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

namespace {

bool same_move(const chess::Move& lhs, const chess::Move& rhs) {
    return lhs.from == rhs.from && lhs.to == rhs.to &&
           lhs.promotion == rhs.promotion && lhs.flag == rhs.flag;
}

chess::Position position_from_fen(const char* fen) {
    const auto parsed = chess::parse_fen(fen);
    assert(std::holds_alternative<chess::Position>(parsed));
    return std::get<chess::Position>(parsed);
}

chess::Move find_move(const chess::Position& position, chess::Square from,
                      chess::Square to) {
    const auto moves = chess::generate_legal_moves(position);
    for (std::uint16_t index = 0; index < moves.size; ++index) {
        if (moves.moves[index].from == from && moves.moves[index].to == to) {
            return moves.moves[index];
        }
    }
    assert(false);
    return {};
}

void test_see_values_through_ordering() {
    // Rxh5 wins an undefended pawn; Qxd5 loses the queen to ...exd5.
    auto position = position_from_fen("4k3/8/4p3/3p3p/8/8/3Q4/K6R w - - 0 1");
    auto moves = chess::generate_legal_moves(position);
    search::MoveOrderingState state;
    search::order_moves(position, moves, state, 0);
    assert(moves.moves[0].to == chess::make_square(7, 4));
    assert(moves.moves[moves.size - 1U].to == chess::make_square(3, 4));
}

}  // namespace

int main() {
    track_allocations = false;
    const auto capture_position = position_from_fen(
        "3q3k/8/8/8/8/8/8/3RK3 w - - 0 1");
    auto capture_moves = chess::generate_legal_moves(capture_position);
    search::MoveOrderingState ordering;
    allocation_count = 0;
    track_allocations = true;
    search::order_moves(capture_position, capture_moves, ordering, 0);
    track_allocations = false;
    assert(allocation_count == 0U);
    const auto winning_capture = find_move(capture_position,
                                           chess::make_square(3, 0),
                                           chess::make_square(3, 7));
    assert(same_move(capture_moves.moves[0], winning_capture));

    const auto quiet_position = chess::Position::startpos();
    const auto hash_move = find_move(quiet_position, chess::make_square(3, 1),
                                     chess::make_square(3, 3));
    const auto killer_move = find_move(quiet_position, chess::make_square(6, 0),
                                       chess::make_square(5, 2));
    const auto history_move = find_move(quiet_position,
                                        chess::make_square(4, 1),
                                        chess::make_square(4, 3));
    ordering.hash_move = hash_move;
    ordering.killers[0][0] = killer_move;
    ordering.history[chess::color_index(chess::Color::White)]
                    [history_move.from][history_move.to] = 999'999;
    auto quiet_moves = chess::generate_legal_moves(quiet_position);
    search::order_moves(quiet_position, quiet_moves, ordering, 0);
    assert(same_move(quiet_moves.moves[0], hash_move));
    assert(same_move(quiet_moves.moves[1], killer_move));
    assert(same_move(quiet_moves.moves[2], history_move));

    test_see_values_through_ordering();
}
