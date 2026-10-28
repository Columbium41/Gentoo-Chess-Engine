#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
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
    assert(search::history_bonus(1) == 48);
    assert(search::history_bonus(64) == search::kHistoryMaxBonus);
    assert(search::history_malus(1) == 48);
    assert(search::history_malus(64) == search::kHistoryMaxBonus);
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

// Continuation history: a quiet cutoff updates every non-null row with the
// butterfly bonus and malus, the combined quiet history weighs the 4-ply row
// by half, entries stay bounded, and age/clear halve/zero them.
void test_continuation_history() {
    const auto position = chess::Position::startpos();
    const auto cutoff = find_move(position, chess::make_square(6, 0),
                                  chess::make_square(5, 2));
    const auto earlier = find_move(position, chess::make_square(0, 1),
                                   chess::make_square(0, 2));
    const auto knight = static_cast<std::size_t>(chess::Piece::WhiteKnight);
    const auto pawn = static_cast<std::size_t>(chess::Piece::WhitePawn);
    auto continuation = std::make_unique<search::ContinuationHistory>();
    search::ButterflyHistory history;
    search::MoveOrderingState state;
    state.history = &history;
    // Rows of three distinct earlier moves (1, 2 and 4 plies back); the
    // 2-ply row is absent at first (e.g. a null move).
    auto& row1 = continuation->row(chess::Piece::BlackPawn,
                                   chess::make_square(4, 4));
    auto& row2 = continuation->row(chess::Piece::WhitePawn,
                                   chess::make_square(4, 3));
    auto& row4 = continuation->row(chess::Piece::WhiteKnight,
                                   chess::make_square(5, 2));
    state.continuation = {&row1, nullptr, &row4};
    search::record_quiet_cutoff(position, cutoff, 4, 0, state, &earlier, 1);
    const int bonus = search::history_bonus(4);
    assert(row1[knight][cutoff.to] == bonus);
    assert(row4[knight][cutoff.to] == bonus);
    assert(row2[knight][cutoff.to] == 0);
    if constexpr (search::kHistoryMalus) {
        assert(row1[pawn][earlier.to] == -bonus);
    }
    // butterfly + cont(1) + cont(4) / 2.
    assert(search::quiet_history(position, cutoff, state) ==
           bonus + bonus + bonus / 2);

    state.continuation = {&row1, &row2, &row4};
    for (int step = 0; step < 10'000; ++step) {
        search::record_quiet_cutoff(position, cutoff, 30, 0, state, &earlier,
                                    1);
    }
    for (const auto* row : {&row1, &row2, &row4}) {
        const int up = (*row)[knight][cutoff.to];
        const int down = (*row)[pawn][earlier.to];
        assert(up > 0 && up <= search::kHistoryMax);
        if constexpr (search::kHistoryMalus) {
            assert(down < 0 && down >= -search::kHistoryMax);
        }
    }
    const int combined = search::quiet_history(position, cutoff, state);
    assert(combined > 0 && combined <= search::kQuietHistoryMax);
    const int value = row2[knight][cutoff.to];
    continuation->age();
    assert(row2[knight][cutoff.to] == value / 2);
    continuation->clear();
    assert(row1[knight][cutoff.to] == 0 && row2[knight][cutoff.to] == 0 &&
           row4[knight][cutoff.to] == 0 && row1[pawn][earlier.to] == 0);

    // A strong continuation entry lifts a quiet move above one with a
    // better butterfly score.
    history.clear();
    const auto e4 = find_move(position, chess::make_square(4, 1),
                              chess::make_square(4, 3));
    history.table[chess::color_index(chess::Color::White)][e4.from][e4.to] =
        2000;
    state.continuation = {&row1, nullptr, nullptr};
    row1[knight][cutoff.to] = 3000;
    auto moves = chess::generate_legal_moves(position);
    search::order_moves(position, moves, state, 0);
    assert(same_move(moves.moves[0], cutoff));
    assert(same_move(moves.moves[1], e4));
}

// Capture history: bonus to the cutoff capture, malus to captures searched
// before it, bounded; it breaks ties between equal-victim captures and is
// halved/cleared by age/clear.
void test_capture_history() {
    // Both rooks can take the d5 pawn (undefended): Rd1xd5 and Rh5xd5.
    const auto position =
        position_from_fen("4k3/8/8/3p3R/8/8/8/K2R4 w - - 0 1");
    const auto file_capture = find_move(position, chess::make_square(3, 0),
                                        chess::make_square(3, 4));
    const auto rank_capture = find_move(position, chess::make_square(7, 4),
                                        chess::make_square(3, 4));
    search::CaptureHistory captures;
    search::MoveOrderingState state;
    state.capture_history = &captures;
    const auto entry = [&](const chess::Move& move) {
        return static_cast<int>(
            captures.table[static_cast<std::size_t>(chess::Piece::WhiteRook)]
                          [move.to][static_cast<std::size_t>(
                              chess::PieceType::Pawn)]);
    };
    // Both moves hit the same entry (same piece, square and victim), so use
    // a cutoff on one and check the shared entry, then a malus-only update.
    search::record_capture_cutoff(position, &file_capture, 5, state, nullptr,
                                  0);
    assert(entry(file_capture) == search::history_bonus(5));
    assert(search::capture_history(position, rank_capture, state) ==
           search::history_bonus(5));
    for (int step = 0; step < 10'000; ++step) {
        search::record_capture_cutoff(position, nullptr, 30, state,
                                      &rank_capture, 1);
        assert(entry(rank_capture) >= -search::kHistoryMax);
    }
    assert(entry(rank_capture) < -search::kHistoryMax / 2);
    for (int step = 0; step < 10'000; ++step) {
        search::record_capture_cutoff(position, &file_capture, 30, state,
                                      nullptr, 0);
        assert(entry(file_capture) <= search::kHistoryMax);
    }
    const int value = entry(file_capture);
    assert(value > search::kHistoryMax / 2);
    captures.age();
    assert(entry(file_capture) == value / 2);
    captures.clear();
    assert(entry(file_capture) == 0);

    // Equal victims (two rooks taking queens): capture history decides.
    const auto queens =
        position_from_fen("4k3/8/8/3q3q/8/8/8/K2R3R w - - 0 1");
    const auto d_capture = find_move(queens, chess::make_square(3, 0),
                                     chess::make_square(3, 4));
    const auto h_capture = find_move(queens, chess::make_square(7, 0),
                                     chess::make_square(7, 4));
    for (const auto& favoured : {d_capture, h_capture}) {
        captures.clear();
        search::record_capture_cutoff(queens, &favoured, 10, state, nullptr,
                                      0);
        auto moves = chess::generate_legal_moves(queens);
        search::order_moves(queens, moves, state, 0);
        assert(same_move(moves.moves[0], favoured));
    }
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
    test_continuation_history();
    test_capture_history();
}
