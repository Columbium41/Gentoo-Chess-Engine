#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <optional>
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
    assert(hit != nullptr);
    assert(hit->key == stored.key);
    assert(same_move(hit->best_move, stored.best_move));
    assert(hit->score == 42);
    assert(hit->depth == 7);
    assert(hit->bound == search::Bound::Lower);
    assert(table.probe(stored.key ^ (1ULL << 48U)) == nullptr);

    table.clear();
    constexpr std::uint64_t stride = 1ULL << 48U;
    table.store(entry(0U * stride, 8));
    table.store(entry(1U * stride, 1));
    table.store(entry(2U * stride, 6));
    table.store(entry(3U * stride, 4));
    table.store(entry(4U * stride, 5));
    assert(table.probe(0U * stride) != nullptr);
    assert(table.probe(1U * stride) == nullptr);
    assert(table.probe(2U * stride) != nullptr);
    assert(table.probe(3U * stride) != nullptr);
    assert(table.probe(4U * stride) != nullptr);

    table.store(entry(0U * stride, 2, 99));
    const auto preserved = table.probe(0U * stride);
    assert(preserved != nullptr);
    assert(preserved->depth == 8);
    assert(preserved->score == 0);

    const auto old_generation = table.probe(2U * stride)->generation;
    table.clear();
    assert(table.probe(2U * stride) == nullptr);
    table.store(entry(2U * stride, 3));
    assert(table.probe(2U * stride)->generation != old_generation);

    table.store(entry(5U * stride, 4));
    const auto aged_generation = table.probe(5U * stride)->generation;
    table.new_search();
    assert(table.probe(5U * stride) != nullptr);
    assert(table.probe(5U * stride)->generation == aged_generation);
    table.store(entry(5U * stride, 5));
    assert(table.probe(5U * stride)->generation != aged_generation);
    table.clear();
    assert(table.probe(5U * stride) == nullptr);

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
    assert(table.probe(dup_key) != nullptr);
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
