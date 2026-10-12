#include <array>
#include <atomic>
#include <cassert>
#include <cstddef>
#include <cstdint>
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

void assert_same_result(const chess::Position& position,
                        const search::SearchResult& baseline,
                        const search::SearchResult& with_table) {
    assert(with_table.depth == baseline.depth);
    assert(with_table.score == baseline.score);
    assert(same_move(with_table.best_move, baseline.best_move));
    assert(with_table.principal_variation.size() ==
           baseline.principal_variation.size());
    for (std::size_t index = 0;
         index < baseline.principal_variation.size(); ++index) {
        assert(same_move(with_table.principal_variation[index],
                         baseline.principal_variation[index]));
    }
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
    // every bound, and a promotion move.
    {
        const std::array<search::Score, 7> scores{
            0, 1, -1, 137, -32000, eval::kMateScore - 3,
            -eval::kMateScore + 3};
        const std::array<search::Bound, 3> bounds{
            search::Bound::Exact, search::Bound::Lower, search::Bound::Upper};
        const std::array<std::int16_t, 4> depths{0, 1, 99, 255};
        const std::array<chess::Move, 3> moves{
            chess::Move{},
            chess::Move{chess::make_square(0, 6), chess::make_square(1, 7),
                        chess::PieceType::Queen, chess::MoveFlag::Promotion},
            chess::Move{chess::make_square(7, 7), chess::make_square(0, 0),
                        chess::PieceType::Knight, chess::MoveFlag::EnPassant}};
        for (const auto score : scores) {
            for (const auto bound : bounds) {
                for (const auto depth : depths) {
                    for (const auto& move : moves) {
                        search::TTEntry in{0xfedcba9876543210ULL, move, score,
                                           depth, bound, 255};
                        const auto out = search::unpack_tt_entry(
                            in.key, search::pack_tt_data(in));
                        assert(out.key == in.key);
                        assert(same_move(out.best_move, in.best_move));
                        assert(out.score == score);
                        assert(out.depth == depth);
                        assert(out.bound == bound);
                        assert(out.generation == 255);
                    }
                }
            }
        }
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
                0};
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
                            hit->bound != want.bound) {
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
    };
    constexpr std::array<Benchmark, 3> benchmarks{{
        {"r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 1",
         4},
        {"7k/4p3/6K1/8/8/8/8/4Q3 w - - 0 1", 3},
        {"3q3k/8/8/8/8/8/8/3RK3 w - - 0 1", 3},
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
        assert_same_result(position, baseline, first_table_result);
        baseline_nodes += baseline.nodes;
        first_table_nodes += first_table_result.nodes;

        // A second completed search cuts off from existing exact TT entries.
        // It must still return the complete legal PV from the fixed-depth
        // baseline, rather than only the hash move at the cutoff.
        search::search(storage, limits);
        const auto& reused_table_result = storage.result();
        assert_same_result(position, baseline, reused_table_result);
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
