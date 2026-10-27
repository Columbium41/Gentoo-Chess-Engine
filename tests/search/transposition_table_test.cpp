#include <array>
#include <atomic>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <optional>
#include <thread>
#include <vector>
#include <variant>

#include "chess/fen.hpp"
#include "chess/movegen.hpp"
#include "chess/types.hpp"
#include "eval/evaluator.hpp"
#include "search/search.hpp"
#include "search/transposition_table.hpp"

namespace {

bool same_move(const chess::Move& lhs, const chess::Move& rhs) {
    return lhs.from == rhs.from && lhs.to == rhs.to &&
           lhs.promotion == rhs.promotion && lhs.flag == rhs.flag;
}

search::TTEntry entry(std::uint64_t key, std::int16_t depth,
                      search::Score score = 0,
                      search::Bound bound = search::Bound::Exact) {
    return search::TTEntry{
        key,
        chess::Move{chess::make_square(4, 1), chess::make_square(4, 3),
                    chess::PieceType::None, chess::MoveFlag::Quiet},
        score,
        depth,
        bound,
        0,
    };
}

chess::Position position_from_fen(const char* fen) {
    const auto parsed = chess::parse_fen(fen);
    assert(std::holds_alternative<chess::Position>(parsed));
    return std::get<chess::Position>(parsed);
}

search::SearchLimits depth_limit(int depth) {
    search::SearchLimits limits;
    limits.depth = depth;
    return limits;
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

void assert_legal_pv(const chess::Position& root,
                     const search::SearchResult& result) {
    auto position = root;
    for (const auto& move : result.principal_variation) {
        assert(is_legal(position, move));
        chess::StateInfo state;
        chess::make_move(position, move, state);
    }
}

// exact: forced positions must give the table-free move and score. In quiet
// positions the table refines pruning evals with TT bounds (reverse
// futility, null move, futility and SEE pruning), so the table search may
// settle on a different near-equal move; it must still be a complete legal
// search with a score close to the table-free one.
void assert_same_result(const chess::Position& position,
                        const search::SearchResult& baseline,
                        const search::SearchResult& with_table, bool exact) {
    assert(with_table.depth == baseline.depth);
    if (exact) {
        assert(with_table.score == baseline.score);
        assert(same_move(with_table.best_move, baseline.best_move));
    } else {
        assert(std::abs(with_table.score - baseline.score) <= 50);
        assert(is_legal(position, with_table.best_move));
    }
    // An equal-scoring continuation may differ from the table-free search;
    // the PV must still be complete enough to start with the best move.
    assert(!with_table.principal_variation.empty());
    assert(same_move(with_table.principal_variation.front(),
                     with_table.best_move));
    assert_legal_pv(position, baseline);
    assert_legal_pv(position, with_table);
}

}  // namespace

int main() {
    search::TranspositionTable table;
    table.resize_megabytes(1);

    const auto stored = entry(0x123456789abcdef0ULL, 7, 42,
                              search::Bound::Lower);
    table.store(stored);
    const auto hit = table.probe(stored.key);
    assert(hit.has_value());
    assert(hit->key == stored.key);
    assert(same_move(hit->best_move, stored.best_move));
    assert(hit->score == 42);
    assert(hit->depth == 7);
    assert(hit->bound == search::Bound::Lower);
    assert(!table.probe(stored.key ^ (1ULL << 48U)).has_value());

    table.clear();
    constexpr std::uint64_t stride = 1ULL << 48U;
    table.store(entry(0U * stride, 8));
    table.store(entry(1U * stride, 1));
    table.store(entry(2U * stride, 6));
    table.store(entry(3U * stride, 4));
    table.store(entry(4U * stride, 5));
    assert(table.probe(0U * stride).has_value());
    assert(!table.probe(1U * stride).has_value());
    assert(table.probe(2U * stride).has_value());
    assert(table.probe(3U * stride).has_value());
    assert(table.probe(4U * stride).has_value());

    table.store(entry(0U * stride, 2, 99));
    const auto preserved = table.probe(0U * stride);
    assert(preserved.has_value());
    assert(preserved->depth == 8);
    assert(preserved->score == 0);

    const auto old_generation = table.probe(2U * stride)->generation;
    table.clear();
    assert(!table.probe(2U * stride).has_value());
    table.store(entry(2U * stride, 3));
    assert(table.probe(2U * stride)->generation != old_generation);

    table.store(entry(5U * stride, 4));
    const auto aged_generation = table.probe(5U * stride)->generation;
    table.new_search();
    assert(table.probe(5U * stride).has_value());
    assert(table.probe(5U * stride)->generation == aged_generation);
    table.store(entry(5U * stride, 5));
    assert(table.probe(5U * stride)->generation != aged_generation);
    table.clear();
    assert(!table.probe(5U * stride).has_value());

    // A key is updated in place even when an earlier slot in its bucket is
    // stale; otherwise an outdated duplicate would resurface after the newer
    // copy is evicted.
    table.clear();
    const std::uint64_t other_key = 0U * stride + 7U;
    const std::uint64_t dup_key = 1U * stride + 7U;
    table.store(entry(other_key, 1, 1));
    table.store(entry(dup_key, 1, 11));
    table.new_search();
    table.store(entry(dup_key, 5, 55));
    assert(table.probe(dup_key)->score == 55);
    table.new_search();
    table.store(entry(2U * stride + 7U, 9));
    assert(table.probe(dup_key).has_value());
    assert(table.probe(dup_key)->score == 55);
    assert(table.probe(dup_key)->depth == 5);

    // Replacing an entry with one that has no real best move keeps the old
    // move for ordering.
    auto no_move = entry(dup_key, 6, 66);
    no_move.best_move = chess::Move{};
    table.store(no_move);
    assert(table.probe(dup_key)->score == 66);
    assert(same_move(table.probe(dup_key)->best_move,
                     entry(dup_key, 0).best_move));

    // Pack/unpack round trip, including negative and mate scores, depth 0,
    // every bound, a promotion move, static evals (none, clamped, extreme)
    // and the ttPv bit.
    {
        const std::array<search::Score, 7> scores{
            0, 1, -1, 137, -32000, eval::kMateScore - 3,
            -eval::kMateScore + 3};
        const std::array<search::Bound, 4> bounds{
            search::Bound::Exact, search::Bound::Lower, search::Bound::Upper,
            search::Bound::None};
        const std::array<std::int16_t, 4> depths{0, 1, 99, 255};
        const std::array<chess::Move, 3> moves{
            chess::Move{},
            chess::Move{chess::make_square(0, 6), chess::make_square(1, 7),
                        chess::PieceType::Queen, chess::MoveFlag::Promotion},
            chess::Move{chess::make_square(7, 7), chess::make_square(0, 0),
                        chess::PieceType::Knight, chess::MoveFlag::EnPassant}};
        const std::array<search::Score, 5> evals{
            search::kNoStaticEval, 0, -9999, 32767, -32767};
        for (const auto score : scores) {
            for (const auto bound : bounds) {
                for (const auto depth : depths) {
                    for (const auto& move : moves) {
                        for (const auto static_eval : evals) {
                            for (const bool tt_pv : {false, true}) {
                                search::TTEntry in{0xfedcba9876543210ULL,
                                                   move,
                                                   score,
                                                   depth,
                                                   bound,
                                                   255,
                                                   static_eval,
                                                   tt_pv};
                                const auto packed = search::pack_tt_entry(in);
                                const auto out = search::unpack_tt_entry(
                                    in.key, packed.data, packed.check);
                                assert(out.has_value());
                                assert(out->key == in.key);
                                assert(same_move(out->best_move, in.best_move));
                                assert(out->score == score);
                                assert(out->depth == depth);
                                assert(out->bound == bound);
                                assert(out->generation == 255);
                                assert(out->static_eval == static_eval);
                                assert(out->tt_pv == tt_pv);
                                // A different high key never matches.
                                assert(!search::unpack_tt_entry(
                                            in.key ^ (1ULL << 40U),
                                            packed.data, packed.check)
                                            .has_value());
                            }
                        }
                    }
                }
            }
        }
        // Out-of-range evals are clamped, never confused with "none".
        search::TTEntry low{1ULL << 20U, chess::Move{}, 0, 1,
                            search::Bound::Exact, 1, -40000, false};
        const auto low_packed = search::pack_tt_entry(low);
        assert(search::unpack_tt_entry(low.key, low_packed.data,
                                       low_packed.check)
                   ->static_eval == -32767);

        // Torn slot: data from one write and check from another write of
        // the same key whose data differs only in low bits (here the move
        // and the low score bits). The pair must read as a miss, not as an
        // entry carrying the other write's eval.
        search::TTEntry first{0x0123456789abcdefULL,
                              chess::Move{chess::make_square(1, 0),
                                          chess::make_square(2, 2),
                                          chess::PieceType::None,
                                          chess::MoveFlag::Quiet},
                              12, 5, search::Bound::Lower, 3, 40, false};
        auto second = first;
        second.best_move.to = chess::make_square(0, 2);
        second.score = 13;
        second.static_eval = -500;
        const auto a = search::pack_tt_entry(first);
        const auto b = search::pack_tt_entry(second);
        assert(!search::unpack_tt_entry(first.key, a.data, b.check)
                    .has_value());
        assert(!search::unpack_tt_entry(first.key, b.data, a.check)
                    .has_value());
    }

    // Eval-only entries (Bound::None) never replace a searched entry for the
    // same key, and are replaced by any searched entry, which keeps their
    // eval when it has none of its own.
    {
        table.clear();
        const std::uint64_t key = 9U * stride + 3U;
        auto eval_only = entry(key, 0, 0, search::Bound::None);
        eval_only.best_move = chess::Move{};
        eval_only.static_eval = 77;
        table.store(eval_only);
        assert(table.probe(key)->bound == search::Bound::None);
        assert(table.probe(key)->static_eval == 77);
        auto searched = entry(key, 0, 5, search::Bound::Lower);
        searched.tt_pv = true;
        table.store(searched);
        assert(table.probe(key)->bound == search::Bound::Lower);
        assert(table.probe(key)->static_eval == 77);
        assert(table.probe(key)->tt_pv);
        table.store(eval_only);
        assert(table.probe(key)->bound == search::Bound::Lower);
        assert(table.probe(key)->score == 5);
    }

    // Concurrent store/probe: every key writes entries whose fields all
    // derive from the key, so any hit must be self-consistent.
    {
        search::TranspositionTable shared;
        shared.resize_megabytes(1);
        const auto make = [](std::uint64_t key) {
            const auto v = static_cast<int>(key % 200U);
            return search::TTEntry{
                key,
                chess::Move{static_cast<chess::Square>(key % 64U),
                            static_cast<chess::Square>(key / 64U % 64U),
                            chess::PieceType::None, chess::MoveFlag::Quiet},
                static_cast<search::Score>(v * 7 - 600),
                static_cast<std::int16_t>(1 + v % 50),
                static_cast<search::Bound>(v % 3),
                0,
                static_cast<search::Score>(v * 13 - 1300),
                v % 2 == 0};
        };
        std::atomic<int> bad{0};
        std::vector<std::thread> threads;
        for (std::uint64_t t = 0; t < 4; ++t) {
            threads.emplace_back([&, t] {
                std::uint64_t x = 0x9E3779B97F4A7C15ULL * (t + 1U);
                for (int i = 0; i < 300000; ++i) {
                    x ^= x << 13U;
                    x ^= x >> 7U;
                    x ^= x << 17U;
                    const std::uint64_t key = (x % 20000U) * 0x9E3779B97F4A7C15ULL;
                    if (i % 2 == 0) {
                        shared.store(make(key));
                    } else if (const auto hit = shared.probe(key)) {
                        const auto want = make(key);
                        if (hit->key != key ||
                            !same_move(hit->best_move, want.best_move) ||
                            hit->score != want.score ||
                            hit->depth != want.depth ||
                            hit->bound != want.bound ||
                            hit->static_eval != want.static_eval ||
                            hit->tt_pv != want.tt_pv) {
                            ++bad;
                        }
                    }
                }
            });
        }
        for (auto& thread : threads) {
            thread.join();
        }
        assert(bad.load() == 0);
    }

    constexpr int ply = 5;
    constexpr search::Score winning_mate = eval::kMateScore - 9;
    constexpr search::Score losing_mate = -eval::kMateScore + 9;
    assert(search::score_to_tt(winning_mate, ply) ==
           eval::kMateScore - 4);
    assert(search::score_from_tt(search::score_to_tt(winning_mate, ply), ply) ==
           winning_mate);
    assert(search::score_to_tt(losing_mate, ply) ==
           -eval::kMateScore + 4);
    assert(search::score_from_tt(search::score_to_tt(losing_mate, ply), ply) ==
           losing_mate);
    assert(search::score_to_tt(137, ply) == 137);
    assert(search::score_from_tt(-137, ply) == -137);

    struct Benchmark {
        const char* fen;
        int depth;
        bool exact;
    };
    constexpr std::array<Benchmark, 3> benchmarks{{
        {"r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 1",
         4, false},
        {"7k/4p3/6K1/8/8/8/8/4Q3 w - - 0 1", 3, true},
        {"3q3k/8/8/8/8/8/8/3RK3 w - - 0 1", 3, true},
    }};
    std::uint64_t baseline_nodes = 0;
    std::uint64_t first_table_nodes = 0;
    std::uint64_t reused_table_nodes = 0;
    for (const auto& benchmark : benchmarks) {
        const auto position = position_from_fen(benchmark.fen);
        const auto limits = depth_limit(benchmark.depth);
        const auto baseline = search::search(position, limits);

        search::SearchStorage storage;
        storage.set_position(position);
        search::search(storage, limits);
        const auto first_table_result = storage.result();
        assert_same_result(position, baseline, first_table_result,
                           benchmark.exact);
        baseline_nodes += baseline.nodes;
        first_table_nodes += first_table_result.nodes;

        // A second completed search cuts off from existing exact TT entries.
        // It must still return the baseline's move and score with a legal
        // PV, rather than only the hash move at the cutoff.
        search::search(storage, limits);
        const auto& reused_table_result = storage.result();
        assert_same_result(position, baseline, reused_table_result,
                           benchmark.exact);
        assert(reused_table_result.nodes <= first_table_result.nodes);
        reused_table_nodes += reused_table_result.nodes;
    }
    assert(first_table_nodes < baseline_nodes ||
           reused_table_nodes < baseline_nodes);

    search::SearchStorage storage;
    storage.resize_transposition_table(1);
    const auto one_megabyte_capacity =
        storage.transposition_table_capacity();
    storage.resize_transposition_table(2);
    assert(storage.transposition_table_capacity() > one_megabyte_capacity);
}
