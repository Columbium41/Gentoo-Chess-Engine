#include <cassert>
#include <cstddef>
#include <cstdint>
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

void test_history_gravity_bounds() {
    static_assert(search::history_bonus(1) == 48);
    static_assert(search::history_bonus(64) == search::kHistoryMaxBonus);
    // Repeated maximal bonuses and maluses saturate at the bound and never
    // pass it, from any starting value in range.
    for (const int start : {-search::kHistoryMax, -1, 0, 1,
                            search::kHistoryMax}) {
        for (const int bonus :
             {1, 48, search::kHistoryMaxBonus, search::kHistoryMax}) {
            auto up = static_cast<std::int16_t>(start);
            auto down = static_cast<std::int16_t>(start);
            for (int step = 0; step < 100'000; ++step) {
                search::apply_history_bonus(up, bonus);
                search::apply_history_bonus(down, -bonus);
                assert(up >= -search::kHistoryMax && up <= search::kHistoryMax);
                assert(down >= -search::kHistoryMax &&
                       down <= search::kHistoryMax);
            }
            assert(up > search::kHistoryMax - search::kHistoryMax / 8);
            assert(down < -search::kHistoryMax + search::kHistoryMax / 8);
        }
    }
    // Alternating signs and varying depths stay in range too.
    std::int16_t mixed = 0;
    for (int step = 0; step < 100'000; ++step) {
        const auto bonus = search::history_bonus(1 + step % 40);
        search::apply_history_bonus(mixed, step % 3 == 0 ? -bonus : bonus);
        assert(mixed >= -search::kHistoryMax && mixed <= search::kHistoryMax);
    }

    // record_quiet_cutoff: bonus to the cutoff move, malus (when enabled) to
    // quiet moves searched before it, both bounded.
    const auto position = chess::Position::startpos();
    const auto cutoff = find_move(position, chess::make_square(6, 0),
                                  chess::make_square(5, 2));
    const auto earlier = find_move(position, chess::make_square(0, 1),
                                   chess::make_square(0, 2));
    search::ButterflyHistory history;
    search::MoveOrderingState state;
    state.history = &history;
    const auto white = chess::color_index(chess::Color::White);
    for (int step = 0; step < 10'000; ++step) {
        search::record_quiet_cutoff(position, cutoff, 30, 0, state, &earlier,
                                    1);
    }
    const int cutoff_value = history.table[white][cutoff.from][cutoff.to];
    const int earlier_value = history.table[white][earlier.from][earlier.to];
    assert(cutoff_value > 0 && cutoff_value <= search::kHistoryMax);
    if constexpr (search::kHistoryMalus) {
        assert(earlier_value < 0 && earlier_value >= -search::kHistoryMax);
    } else {
        assert(earlier_value == 0);
    }
    history.age();
    assert(history.table[white][cutoff.from][cutoff.to] == cutoff_value / 2);
    history.clear();
    assert(history.table[white][cutoff.from][cutoff.to] == 0);
    assert(history.table[white][earlier.from][earlier.to] == 0);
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
    search::ButterflyHistory history;
    ordering.history = &history;
    history.table[chess::color_index(chess::Color::White)]
                 [history_move.from][history_move.to] = search::kHistoryMax;
    auto quiet_moves = chess::generate_legal_moves(quiet_position);
    search::order_moves(quiet_position, quiet_moves, ordering, 0);
    assert(same_move(quiet_moves.moves[0], hash_move));
    assert(same_move(quiet_moves.moves[1], killer_move));
    assert(same_move(quiet_moves.moves[2], history_move));

    test_see_values_through_ordering();
    test_history_gravity_bounds();
}
