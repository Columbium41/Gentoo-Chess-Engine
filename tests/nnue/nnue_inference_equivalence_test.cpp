#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <random>
#include <utility>
#include <vector>

#include "chess/movegen.hpp"
#include "chess/position.hpp"
#include "nnue/accumulator.hpp"
#include "nnue/nnue.hpp"

namespace {

std::vector<float> random_values(std::mt19937& rng, std::size_t count) {
    std::uniform_real_distribution<float> distribution(-0.05F, 0.05F);
    std::vector<float> values(count);
    for (auto& value : values) {
        value = distribution(rng);
    }
    return values;
}

nnue::NnueNetwork random_network(
    std::size_t size = nnue::kDefaultAccumulatorSize,
    std::size_t hidden = nnue::kHiddenSize) {
    std::mt19937 rng(7);
    nnue::NetworkParameters parameters;
    parameters.accumulator_size = size;
    parameters.hidden_size = hidden;
    const auto features = parameters.feature_count;
    parameters.white_bias = random_values(rng, size);
    parameters.black_bias = random_values(rng, size);
    parameters.white_transformer = random_values(rng, features * size);
    parameters.black_transformer = random_values(rng, features * size);
    parameters.linear1 = random_values(rng, hidden * size * 2U);
    parameters.linear1_bias = random_values(rng, hidden);
    parameters.linear2 = random_values(rng, hidden * hidden);
    parameters.linear2_bias = random_values(rng, hidden);
    parameters.output = random_values(rng, hidden);
    parameters.output_bias = 0.01F;
    parameters.output_scale = 600.0F;
    return nnue::NnueNetwork::from_parameters(std::move(parameters));
}

std::vector<float> snapshot(const nnue::Accumulator& accumulator) {
    std::vector<float> values;
    for (const auto color : {chess::Color::White, chess::Color::Black}) {
        const auto view = accumulator.values(color);
        values.insert(values.end(), view.begin(), view.end());
    }
    return values;
}

// Exact restore: walk random legal games, update on the way down, restore on
// the way back, and require bit-identical values at each level.
bool restore_is_exact(const nnue::NnueNetwork& network) {
    std::mt19937 rng(11);
    bool exact = true;
    for (int game = 0; game < 40; ++game) {
        auto position = chess::Position::startpos();
        nnue::Accumulator accumulator(network);
        accumulator.rebuild(position);
        std::vector<std::vector<float>> saved;
        std::vector<std::pair<chess::Move, chess::StateInfo>> line;
        for (int ply = 0; ply < 60; ++ply) {
            const auto moves = chess::generate_legal_moves(position);
            if (moves.size == 0) {
                break;
            }
            saved.push_back(snapshot(accumulator));
            const auto move = moves.moves[rng() % moves.size];
            chess::StateInfo state;
            chess::make_move(position, move, state);
            accumulator.update(position, move, state);
            line.emplace_back(move, state);
            assert(accumulator.equals_rebuild(position));
        }
        while (!line.empty()) {
            const auto [move, state] = line.back();
            line.pop_back();
            chess::unmake_move(position, move, state);
            accumulator.restore(position, move, state);
            if (snapshot(accumulator) != saved.back()) {
                exact = false;
            }
            assert(accumulator.equals_rebuild(position));
            saved.pop_back();
        }
    }
    return exact;
}

// A restore without a matching StateInfo update (empty snapshot stack) must
// still fall back to the reverse delta and resynchronize the accumulator.
void assert_restore_without_snapshot_falls_back(
    const nnue::NnueNetwork& network) {
    std::mt19937 rng(13);
    auto position = chess::Position::startpos();
    for (int ply = 0; ply < 30; ++ply) {
        const auto moves = chess::generate_legal_moves(position);
        if (moves.size == 0) {
            break;
        }
        const auto before = position;
        const auto move = moves.moves[rng() % moves.size];
        nnue::Accumulator accumulator(network);
        accumulator.rebuild(before);
        chess::StateInfo state;
        chess::make_move(position, move, state);
        accumulator.update(before, move, position);
        assert(accumulator.equals_rebuild(position));
        chess::unmake_move(position, move, state);
        accumulator.restore(position, move, state);
        assert(accumulator.equals_rebuild(position));
        chess::make_move(position, move, state);
    }
}

struct EquivalenceStats {
    std::size_t positions = 0;
    float max_float_difference = 0.0F;
    int max_integer_difference = 0;
};

// Fast evaluation against the scalar reference on random-walk positions, both
// sides to move, with the production StateInfo update path.
EquivalenceStats assert_fast_matches_reference(
    const nnue::NnueNetwork& network, std::size_t count) {
    std::mt19937 rng(17);
    EquivalenceStats stats;
    while (stats.positions < count) {
        auto position = chess::Position::startpos();
        nnue::Accumulator accumulator(network);
        accumulator.rebuild(position);
        std::vector<std::pair<chess::Move, chess::StateInfo>> line;
        for (int ply = 0; ply < 80 && stats.positions < count; ++ply) {
            const auto moves = chess::generate_legal_moves(position);
            if (moves.size == 0) {
                break;
            }
            const auto move = moves.moves[rng() % moves.size];
            chess::StateInfo state;
            chess::make_move(position, move, state);
            accumulator.update(position, move, state);
            line.emplace_back(move, state);
            for (const auto side : {chess::Color::White, chess::Color::Black}) {
                const float fast = network.evaluate_float(accumulator, side);
                const float reference =
                    nnue::reference_evaluate_float(network, accumulator, side);
                const float difference = std::fabs(fast - reference);
                assert(difference <=
                       1.0e-3F * std::max(1.0F, std::fabs(reference)));
                const auto rounded_reference =
                    static_cast<int>(std::lround(std::clamp(
                        reference,
                        -static_cast<float>(nnue::kNormalScoreLimit),
                        static_cast<float>(nnue::kNormalScoreLimit))));
                const int integer_difference = std::abs(
                    network.evaluate(accumulator, side) - rounded_reference);
                assert(integer_difference <= 1);
                stats.max_float_difference =
                    std::max(stats.max_float_difference, difference);
                stats.max_integer_difference =
                    std::max(stats.max_integer_difference, integer_difference);
            }
            ++stats.positions;
        }
        while (!line.empty()) {
            const auto [move, state] = line.back();
            line.pop_back();
            chess::unmake_move(position, move, state);
            accumulator.restore(position, move, state);
        }
        assert(accumulator.equals_rebuild(position));
    }
    return stats;
}

void print_stats(const char* name, const EquivalenceStats& stats) {
    std::cout << name << "\tpositions=" << stats.positions
              << "\tmax_abs_float_difference=" << stats.max_float_difference
              << "\tmax_integer_difference=" << stats.max_integer_difference
              << '\n';
}

}  // namespace

int main() {
    const auto network = random_network();
    const bool exact = restore_is_exact(network);
    std::cout << "exact_restore\t" << (exact ? "yes" : "no") << '\n';
    assert(exact);
    assert_restore_without_snapshot_falls_back(network);
    print_stats("random_network", assert_fast_matches_reference(network, 2000));

    // 512-wide networks (both supported hidden widths) use the same snapshot
    // stack with a wider stride; restore stays exact and fast == reference.
    for (const std::size_t hidden : {std::size_t{32}, std::size_t{16}}) {
        const auto wide = random_network(nnue::kMaxAccumulatorSize, hidden);
        assert(wide.parameters().accumulator_size == 512U);
        assert(restore_is_exact(wide));
        assert_restore_without_snapshot_falls_back(wide);
        print_stats(hidden == 32U ? "random_network_512_32"
                                  : "random_network_512_16",
                    assert_fast_matches_reference(wide, 1000));
    }

#ifdef NNUE_REAL_NETWORK_PATH
    const std::filesystem::path real_path(NNUE_REAL_NETWORK_PATH);
    if (std::filesystem::is_regular_file(real_path)) {
        const auto real_network = nnue::NnueNetwork::load(real_path);
        assert(restore_is_exact(real_network));
        print_stats("real_network",
                    assert_fast_matches_reference(real_network, 2000));
    } else {
        std::cout << "real_network\tskipped (absent: " << real_path.string()
                  << ")\n";
    }
#endif
    std::cout << "nnue_inference_equivalence\tpassed\n";
    return EXIT_SUCCESS;
}
