#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <type_traits>
#include <variant>

#include "chess/fen.hpp"
#include "chess/movegen.hpp"
#include "search/search.hpp"

namespace {

chess::Position position_from_fen(const char* fen) {
    const auto result = chess::parse_fen(fen);
    assert(std::holds_alternative<chess::Position>(result));
    return std::get<chess::Position>(result);
}

bool same_move(const chess::Move& lhs, const chess::Move& rhs) {
    return lhs.from == rhs.from && lhs.to == rhs.to &&
           lhs.promotion == rhs.promotion && lhs.flag == rhs.flag;
}

bool is_legal(const chess::Position& position, const chess::Move& move) {
    const auto moves = chess::generate_legal_moves(position);
    for (std::uint16_t index = 0; index < moves.size; ++index) {
        if (same_move(moves.moves[index], move)) {
            return true;
        }
    }
    return false;
}

bool is_checkmate_after(const chess::Position& position,
                        const chess::Move& move) {
    if (!is_legal(position, move)) {
        return false;
    }
    auto child = position;
    chess::StateInfo state;
    chess::make_move(child, move, state);
    return child.in_check(child.side_to_move()) &&
           chess::generate_legal_moves(child).size == 0;
}

void assert_legal_pv(const chess::Position& root,
                     const search::SearchResult& result) {
    auto position = root;
    for (const auto& move : result.principal_variation) {
        assert(is_legal(position, move));
        chess::StateInfo state;
        chess::make_move(position, move, state);
    }
}

search::SearchLimits depth_limit(int depth) {
    search::SearchLimits limits;
    limits.depth = depth;
    return limits;
}

void play_move(chess::Position& position, chess::Square from,
               chess::Square to) {
    const auto moves = chess::generate_legal_moves(position);
    for (std::uint16_t index = 0; index < moves.size; ++index) {
        if (moves.moves[index].from != from || moves.moves[index].to != to) {
            continue;
        }
        chess::StateInfo state;
        chess::make_move(position, moves.moves[index], state);
        return;
    }
    std::abort();
}

}  // namespace

int main() {
    const auto mate_in_one = position_from_fen(
        "7k/8/6K1/6Q1/8/8/8/8 w - - 0 1");
    const auto mate_one_result = search::search(mate_in_one, depth_limit(1));
    assert(mate_one_result.depth == 1);
    assert(mate_one_result.score >= eval::kMateScore - 2);
    assert(is_checkmate_after(mate_in_one, mate_one_result.best_move));
    assert_legal_pv(mate_in_one, mate_one_result);
    assert(same_move(mate_one_result.principal_variation.front(),
                     mate_one_result.best_move));

    const auto forced_mate_in_two = position_from_fen(
        "7k/4p3/6K1/8/8/8/8/4Q3 w - - 0 1");
    const auto mate_two_result =
        search::search(forced_mate_in_two, depth_limit(3));
    assert(mate_two_result.depth == 3);
    assert(mate_two_result.score >= eval::kMateScore - 4);
    assert(mate_two_result.principal_variation.size() >= 3U);
    assert_legal_pv(forced_mate_in_two, mate_two_result);
    assert(same_move(mate_two_result.principal_variation.front(),
                     mate_two_result.best_move));

    // Aspiration widening must keep mate scores exact at greater depth.
    const auto deep_mate = search::search(forced_mate_in_two, depth_limit(7));
    assert(deep_mate.depth == 7);
    assert(deep_mate.score >= eval::kMateScore - 4);
    assert(is_legal(forced_mate_in_two, deep_mate.best_move));

    // A large score swing (winning a queen) forces aspiration re-searches.
    const auto swing = position_from_fen(
        "4k3/8/8/3q4/8/8/3Q4/3QK3 b - - 0 1");
    const auto swing_result = search::search(swing, depth_limit(6));
    assert(swing_result.depth == 6);
    assert(is_legal(swing, swing_result.best_move));
    assert_legal_pv(swing, swing_result);

    const auto stalemate = position_from_fen(
        "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1");
    const auto stalemate_result = search::search(stalemate, depth_limit(4));
    assert(stalemate_result.score == 0);
    assert(stalemate_result.depth == 0);
    assert(stalemate_result.principal_variation.empty());

    const auto checkmate = position_from_fen(
        "7k/6Q1/6K1/8/8/8/8/8 b - - 0 1");
    const auto checkmate_result = search::search(checkmate, depth_limit(4));
    assert(checkmate_result.score <= -eval::kMateScore);
    assert(checkmate_result.depth == 0);
    assert(checkmate_result.principal_variation.empty());

    const auto capture = position_from_fen(
        "3q3k/8/8/8/8/8/8/3RK3 w - - 0 1");
    const auto capture_result = search::search(capture, depth_limit(1));
    assert(capture_result.best_move.from == chess::make_square(3, 0));
    assert(capture_result.best_move.to == chess::make_square(3, 7));
    assert(capture_result.best_move.flag == chess::MoveFlag::Capture);
    assert_legal_pv(capture, capture_result);
    assert(same_move(capture_result.principal_variation.front(),
                     capture_result.best_move));

    const auto opening = position_from_fen(
        "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2");
    const auto opening_result = search::search(opening, depth_limit(5));
    assert(opening_result.depth == 5);
    assert(is_legal(opening, opening_result.best_move));
    assert(!opening_result.principal_variation.empty());
    assert_legal_pv(opening, opening_result);

    // Explicit depth must not disable carrying the completed root move.
    // These budgets previously completed only depth three without TT and
    // four with TT. No particular opening move is required.
    const auto start = chess::Position::startpos();
    search::SearchLimits iterative_limits;
    iterative_limits.depth = 8;
    for (const bool use_table : {false, true}) {
        iterative_limits.nodes = use_table ? 10000 : 4000;
        search::SearchStorage storage;
        storage.set_position(start);
        search::SearchResult iterative_result;
        if (use_table) {
            search::search(storage, iterative_limits);
            iterative_result = storage.result();
        } else {
            iterative_result = search::search(start, iterative_limits);
        }
        assert(iterative_result.depth >= (use_table ? 5 : 4));
        assert(iterative_result.nodes == *iterative_limits.nodes);
        assert(!iterative_result.principal_variation.empty());
        assert(same_move(iterative_result.best_move,
                         iterative_result.principal_variation.front()));
        assert_legal_pv(start, iterative_result);

        // The same policy applies without a depth cap; interruption must
        // retain the accepted result.
        auto interrupted_limits = iterative_limits;
        interrupted_limits.depth.reset();
        interrupted_limits.nodes = *iterative_limits.nodes + 1;
        interrupted_limits.move_time = std::chrono::hours(1);
        interrupted_limits.infinite = true;
        search::SearchResult interrupted_result;
        if (use_table) {
            // Same starting state as the first search: no TT entries and no
            // learned history (correction history changes evals).
            storage.clear_transposition_table();
            storage.clear_history();
            search::search(storage, interrupted_limits);
            interrupted_result = storage.result();
        } else {
            interrupted_result = search::search(start, interrupted_limits);
        }
        assert(interrupted_result.nodes == *interrupted_limits.nodes);
        assert(interrupted_result.depth == iterative_result.depth);
        assert(interrupted_result.score == iterative_result.score);
        assert(same_move(interrupted_result.best_move,
                         iterative_result.best_move));
        assert(interrupted_result.principal_variation.size() ==
               iterative_result.principal_variation.size());
        for (std::size_t index = 0;
             index < iterative_result.principal_variation.size(); ++index) {
            assert(same_move(interrupted_result.principal_variation[index],
                             iterative_result.principal_variation[index]));
        }
        assert_legal_pv(start, interrupted_result);
    }

    auto node_limited = depth_limit(8);
    node_limited.nodes = 1;
    const auto node_result = search::search(mate_in_one, node_limited);
    assert(node_result.nodes <= 1U);
    assert(is_legal(mate_in_one, node_result.best_move));

    auto standalone_nodes = search::SearchLimits{};
    standalone_nodes.nodes = 5000;
    const auto standalone_node_result =
        search::search(capture, standalone_nodes);
    assert(standalone_node_result.depth >= 2);

    auto time_limited = search::SearchLimits{};
    time_limited.move_time = std::chrono::milliseconds(0);
    const auto time_result = search::search(mate_in_one, time_limited);
    assert(time_result.depth == 0);
    assert(is_legal(mate_in_one, time_result.best_move));

    auto repeated = chess::Position::startpos();
    for (int cycle = 0; cycle < 2; ++cycle) {
        play_move(repeated, chess::make_square(6, 0),
                  chess::make_square(5, 2));
        play_move(repeated, chess::make_square(6, 7),
                  chess::make_square(5, 5));
        play_move(repeated, chess::make_square(5, 2),
                  chess::make_square(6, 0));
        play_move(repeated, chess::make_square(5, 5),
                  chess::make_square(6, 7));
    }
    assert(chess::is_threefold_repetition(repeated));
    const auto repeated_result = search::search(repeated, depth_limit(4));
    assert(repeated_result.score == 0);
    assert(repeated_result.depth == 0);
    assert(repeated_result.principal_variation.empty());
    assert(is_legal(repeated, repeated_result.best_move));

    const auto fifty_move = position_from_fen(
        "4k3/8/8/8/8/8/8/R3K3 w - - 100 1");
    assert(chess::generate_legal_moves(fifty_move).size != 0U);
    search::SearchLimits limits;
    limits.depth = 3;
    assert(search::search(fifty_move, limits).score == 0);

    const auto pinned_search = position_from_fen(
        "4r1k1/8/8/8/8/8/4R3/4K3 w - - 0 1");
    const auto pinned_result = search::search(pinned_search, depth_limit(2));
    assert(is_legal(pinned_search, pinned_result.best_move));
    assert(std::abs(pinned_result.score) < eval::kMateScore);

    // Pawn correction history: bounded gravity updates move an entry toward
    // the error's sign, saturate at kCorrectionLimit, and give corrections of
    // at most kCorrectionLimit / kCorrectionGrain centipawns.
    {
        auto correction = std::make_unique<search::PawnCorrectionHistory>();
        const std::uint64_t pawn_key = 0x1234U;
        correction->update(chess::Color::White, pawn_key, 40, 8);
        assert(correction->correction(chess::Color::White, pawn_key) == 5);
        assert(correction->correction(chess::Color::Black, pawn_key) == 0);
        for (int i = 0; i < 200; ++i) {
            correction->update(chess::Color::White, pawn_key, 5000, 60);
        }
        const auto high = correction->entry(chess::Color::White, pawn_key);
        assert(high > 0 && high <= search::kCorrectionLimit);
        assert(correction->correction(chess::Color::White, pawn_key) <=
               search::kCorrectionLimit / search::kCorrectionGrain);
        for (int i = 0; i < 400; ++i) {
            correction->update(chess::Color::White, pawn_key, -5000, 60);
        }
        const auto low = correction->entry(chess::Color::White, pawn_key);
        assert(low < 0 && low >= -search::kCorrectionLimit);
        correction->clear();
        assert(correction->entry(chess::Color::White, pawn_key) == 0);
    }

    // A search trains this storage's correction table; it persists into the
    // next search and clear_history (ucinewgame) resets it.
    {
        const auto middlegame = position_from_fen(
            "r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - "
            "- 0 1");
        const auto nonzero_entries = [](const search::PawnCorrectionHistory&
                                            table) {
            int count = 0;
            for (const auto& side : table.table) {
                for (const auto value : side) {
                    assert(value >= -search::kCorrectionLimit &&
                           value <= search::kCorrectionLimit);
                    count += value != 0 ? 1 : 0;
                }
            }
            return count;
        };
        search::SearchStorage storage;
        storage.set_position(middlegame);
        search::search(storage, depth_limit(6));
        const auto trained = nonzero_entries(storage.correction_history());
        assert(trained > 0);
        storage.set_position(chess::Position::startpos());
        search::search(storage, depth_limit(2));
        assert(nonzero_entries(storage.correction_history()) >= 1);
        storage.clear_history();
        assert(nonzero_entries(storage.correction_history()) == 0);
    }

    // Late-move reduction formula (stage 3). At depth 20, move 20 the log
    // table gives 4 plies; each adjustment moves it by one ply, history at
    // the bound by two, captures start one ply lower, and the result stays
    // in [0, depth - 2].
    {
        search::LateMoveReductionInput base;
        base.depth = 20;
        base.move_index = 20;
        base.improving = true;
        const auto reduce = [&](auto&& change) {
            auto input = base;
            change(input);
            return search::late_move_reduction(input);
        };
        using Input = search::LateMoveReductionInput;
        assert(reduce([](Input&) {}) == 4);
        assert(reduce([](Input& in) { in.cut_node = true; }) == 5);
        assert(reduce([](Input& in) { in.tt_pv = true; }) == 3);
        assert(reduce([](Input& in) { in.improving = false; }) == 5);
        assert(reduce([](Input& in) { in.gives_check = true; }) == 3);
        assert(reduce([](Input& in) { in.killer = true; }) == 3);
        assert(reduce([](Input& in) { in.tt_move_capture = true; }) == 5);
        assert(reduce([](Input& in) { in.history = search::kQuietHistoryMax; }) ==
               2);
        assert(reduce([](Input& in) { in.history = -search::kQuietHistoryMax; }) ==
               6);
        // Half the history bound is one ply; small scores round to none.
        assert(reduce([](Input& in) {
                   in.history = search::kQuietHistoryMax / 2;
               }) == 3);
        assert(reduce([](Input& in) { in.history = 1000; }) == 4);
        // Captures: one ply less, and the quiet-only inputs are ignored.
        assert(reduce([](Input& in) { in.quiet = false; }) == 3);
        assert(reduce([](Input& in) {
                   in.quiet = false;
                   in.killer = true;
                   in.tt_move_capture = true;
                   in.history = search::kQuietHistoryMax;
               }) == 3);
        // Clamps: never negative, never below a reduced depth of 1.
        assert(reduce([](Input& in) {
                   in.tt_pv = true;
                   in.gives_check = true;
                   in.killer = true;
                   in.history = search::kQuietHistoryMax;
               }) == 0);
        assert(reduce([](Input& in) {
                   in.depth = 4;
                   in.move_index = 60;
                   in.cut_node = true;
                   in.improving = false;
                   in.history = -search::kQuietHistoryMax;
               }) == 2);
        assert(reduce([](Input& in) { in.depth = 2; }) == 0);
    }

    // Singular-extension search isolation (stage 4): the excluded-move
    // search neither cuts off on the node's TT entry nor overwrites it.
    {
        // Rxd8+ wins the queen; without it White loses material.
        const auto position = position_from_fen("3q3k/8/8/8/8/8/8/3RK3 w - - 0 1");
        const auto rook_takes = chess::Move{chess::make_square(3, 0),
                                            chess::make_square(3, 7), chess::PieceType::None,
                                            chess::MoveFlag::Capture};
        assert(is_legal(position, rook_takes));
        search::TranspositionTable table;
        table.resize_megabytes(1);
        const search::TTEntry stored{position.key(), rook_takes, 5000, 60,
                                     search::Bound::Exact, 0, 123, true};
        table.store(stored);
        const auto score =
            search::excluded_move_search(position, rook_takes, 6, 0, table);
        // A TT cutoff would return 5000; the real answer fails low.
        assert(score < 0);
        const auto after = table.probe(position.key());
        assert(after.has_value());
        assert(same_move(after->best_move, rook_takes));
        assert(after->score == stored.score && after->depth == stored.depth &&
               after->bound == stored.bound &&
               after->static_eval == stored.static_eval && after->tt_pv);

        // Excluding the only legal move fails low at beta - 1 and stores
        // nothing for the node.
        const auto forced = position_from_fen("k7/8/8/8/8/8/1q6/K7 w - - 0 1");
        const auto king_takes = chess::Move{chess::make_square(0, 0),
                                            chess::make_square(1, 1), chess::PieceType::None,
                                            chess::MoveFlag::Capture};
        assert(chess::generate_legal_moves(forced).size == 1U);
        assert(is_legal(forced, king_takes));
        search::TranspositionTable empty_table;
        empty_table.resize_megabytes(1);
        assert(search::excluded_move_search(forced, king_takes, 6, 50,
                                            empty_table) == 49);
        assert(!empty_table.probe(forced.key()).has_value());
    }

    // Singular extensions fire in a normal search, and their counters add
    // up: every extension, multi-cut and negative extension comes from a
    // singular search.
    {
        const auto middlegame = position_from_fen(
            "r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - "
            "- 0 1");
        // Singular extensions need a TT, so use SearchStorage (the stateless
        // search has none).
        search::SearchStorage storage;
        storage.set_position(middlegame);
        search::search(storage, depth_limit(10));
        const auto& result = storage.result();
        assert(is_legal(middlegame, result.best_move));
        assert(result.singular_searches > 0U);
        assert(result.singular_extensions + result.double_extensions > 0U);
        assert(result.singular_extensions + result.double_extensions +
                   result.multi_cuts + result.negative_extensions <=
               result.singular_searches);
    }

    // Continuation and capture history are trained by a search, kept by
    // SearchStorage, and reset by clear_history.
    {
        const auto count_nonzero = [](const auto& table, auto&& self)
            -> long long {
            if constexpr (std::is_integral_v<std::decay_t<decltype(table)>>) {
                assert(table >= -search::kHistoryMax &&
                       table <= search::kHistoryMax);
                return table != 0 ? 1 : 0;
            } else {
                long long count = 0;
                for (const auto& inner : table) {
                    count += self(inner, self);
                }
                return count;
            }
        };
        search::SearchStorage storage;
        storage.set_position(position_from_fen(
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q2/PPPBBPPP/R3K2R w KQkq - "
            "0 1"));
        search::search(storage, depth_limit(7));
        assert(count_nonzero(storage.continuation_history().table,
                             count_nonzero) > 0);
        assert(count_nonzero(storage.capture_history().table,
                             count_nonzero) > 0);
        storage.clear_history();
        assert(count_nonzero(storage.continuation_history().table,
                             count_nonzero) == 0);
        assert(count_nonzero(storage.capture_history().table,
                             count_nonzero) == 0);
    }
}
