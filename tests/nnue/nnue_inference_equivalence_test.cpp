#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <random>
#include <utility>
#include <vector>

#include "chess/movegen.hpp"
#include "chess/position.hpp"
#include "nnue/accumulator.hpp"
#include "nnue/integer_network.hpp"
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

// Random v1-style network: every value is float(int16) * scale, as
// WeightFile::load decodes it, so it runs integer inference. Transformer
// entries in [-transformer_limit, transformer_limit] and linear1 entries in
// [-dense_limit, dense_limit] at scale 1e-4 (the exporter's scale).
nnue::NetworkParameters random_quantized_parameters(
    std::size_t size, std::size_t hidden, int transformer_limit,
    int dense_limit, unsigned seed) {
    std::mt19937 rng(seed);
    constexpr float kScale = 1.0e-4F;
    const auto values = [&](std::size_t count, int limit) {
        std::uniform_int_distribution<int> distribution(-limit, limit);
        std::vector<float> result(count);
        for (auto& value : result) {
            value = static_cast<float>(
                        static_cast<std::int16_t>(distribution(rng))) *
                    kScale;
        }
        return result;
    };
    nnue::NetworkParameters parameters;
    parameters.accumulator_size = size;
    parameters.hidden_size = hidden;
    parameters.transformer_scale = kScale;
    parameters.dense_scale = kScale;
    const auto features = parameters.feature_count;
    parameters.white_bias = values(size, 2000);
    parameters.black_bias = values(size, 2000);
    parameters.white_transformer = values(features * size, transformer_limit);
    parameters.black_transformer = values(features * size, transformer_limit);
    parameters.linear1 = values(hidden * size * 2U, dense_limit);
    parameters.linear1_bias = values(hidden, 2000);
    parameters.linear2 = values(hidden * hidden, 5000);
    parameters.linear2_bias = values(hidden, 2000);
    parameters.output = values(hidden, 5000);
    parameters.output_bias = 0.01F;
    parameters.output_scale = 100.0F;
    return parameters;
}

// Integer network whose first-layer half sums exceed INT32_MAX but stay in
// an interval narrower than 2^32, so the modular_halves path must wrap and
// recover them. Every accumulator channel stays at least 12000 - 30 * 200
// = 6000, so each half sum has magnitude above 256 * 1550 * 6000 > 2^31.
// Even rows sum positive and odd rows negative; the biases bring each
// hidden value back near the unclamped range.
nnue::NetworkParameters wrapping_parameters() {
    auto parameters = random_quantized_parameters(256, nnue::kHiddenSize,
                                                  200, 1, 37);
    constexpr float kScale = 1.0e-4F;
    std::mt19937 rng(41);
    std::uniform_int_distribution<int> bias(12000, 32767);
    std::uniform_int_distribution<int> noise(-50, 50);
    for (auto* values : {&parameters.white_bias, &parameters.black_bias}) {
        for (auto& value : *values) {
            value = static_cast<float>(bias(rng)) * kScale;
        }
    }
    const auto inputs = 2U * parameters.accumulator_size;
    for (std::size_t row = 0; row < parameters.hidden_size; ++row) {
        const int sign = row % 2U == 0U ? 1 : -1;
        for (std::size_t column = 0; column < inputs; ++column) {
            parameters.linear1[row * inputs + column] =
                static_cast<float>(sign * (1600 + noise(rng))) * kScale;
        }
        // About two halves of 256 inputs near the 1.0 clamp times 0.16.
        parameters.linear1_bias[row] = static_cast<float>(-sign) * 81.0F;
    }
    return parameters;
}

// The same parameters without quantization scales: the float path.
nnue::NnueNetwork float_twin(const nnue::NnueNetwork& network) {
    auto parameters = network.parameters();
    parameters.transformer_scale = 0.0F;
    parameters.dense_scale = 0.0F;
    auto twin = nnue::NnueNetwork::from_parameters(std::move(parameters));
    assert(!twin.uses_integer_inference());
    return twin;
}

// Float or integer values (whichever the network uses), exactly.
std::vector<double> snapshot(const nnue::Accumulator& accumulator) {
    std::vector<double> values;
    for (const auto color : {chess::Color::White, chess::Color::Black}) {
        for (const float value : accumulator.values(color)) {
            values.push_back(value);
        }
        for (const std::int32_t value : accumulator.integer_values(color)) {
            values.push_back(value);
        }
    }
    assert(!values.empty());
    return values;
}

// King-move refresh cache: one accumulator reused across many random games
// (as a search reuses its accumulator), so cache entries are refreshed from
// unrelated earlier positions. Every update must equal a full rebuild.
// Returns the number of king moves checked.
std::size_t refresh_cache_is_exact(const nnue::NnueNetwork& network) {
    std::mt19937 rng(43);
    nnue::Accumulator accumulator(network);
    std::size_t king_moves = 0;
    for (int game = 0; game < 30; ++game) {
        auto position = chess::Position::startpos();
        accumulator.rebuild(position);
        std::vector<std::pair<chess::Move, chess::StateInfo>> line;
        for (int ply = 0; ply < 100; ++ply) {
            const auto moves = chess::generate_legal_moves(position);
            if (moves.size == 0) {
                break;
            }
            const auto move = moves.moves[rng() % moves.size];
            chess::StateInfo state;
            chess::make_move(position, move, state);
            accumulator.update(position, move, state);
            line.emplace_back(move, state);
            if (chess::piece_type(state.moving_piece) ==
                chess::PieceType::King) {
                ++king_moves;
            }
            assert(accumulator.equals_rebuild(position));
        }
        while (!line.empty()) {
            const auto [move, state] = line.back();
            line.pop_back();
            chess::unmake_move(position, move, state);
            accumulator.restore(position, move, state);
        }
        assert(accumulator.equals_rebuild(position));
    }
    return king_moves;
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
        std::vector<std::vector<double>> saved;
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

// Integer inference against the float path on the same weights (the twin
// keeps its own float accumulator), over random-walk positions with
// incremental updates. Not bit-identical: the float path rounds every
// accumulator add, the integer path is exact.
EquivalenceStats compare_integer_with_float(const nnue::NnueNetwork& network,
                                            std::size_t count) {
    assert(network.uses_integer_inference());
    const auto twin = float_twin(network);
    std::mt19937 rng(19);
    EquivalenceStats stats;
    while (stats.positions < count) {
        auto position = chess::Position::startpos();
        nnue::Accumulator accumulator(network);
        nnue::Accumulator twin_accumulator(twin);
        accumulator.rebuild(position);
        twin_accumulator.rebuild(position);
        assert(accumulator.is_integer() && !twin_accumulator.is_integer());
        for (int ply = 0; ply < 80 && stats.positions < count; ++ply) {
            const auto moves = chess::generate_legal_moves(position);
            if (moves.size == 0) {
                break;
            }
            const auto move = moves.moves[rng() % moves.size];
            chess::StateInfo state;
            chess::make_move(position, move, state);
            accumulator.update(position, move, state);
            twin_accumulator.update(position, move, state);
            for (const auto side : {chess::Color::White, chess::Color::Black}) {
                const float integer = network.evaluate_float(accumulator, side);
                const float floating =
                    twin.evaluate_float(twin_accumulator, side);
                const float difference = std::fabs(integer - floating);
                assert(difference <=
                       1.0e-3F * std::max(1.0F, std::fabs(floating)));
                const int integer_difference =
                    std::abs(network.evaluate(accumulator, side) -
                             twin.evaluate(twin_accumulator, side));
                assert(integer_difference <= 1);
                stats.max_float_difference =
                    std::max(stats.max_float_difference, difference);
                stats.max_integer_difference =
                    std::max(stats.max_integer_difference, integer_difference);
            }
            // The integer refresh equals the incremental state exactly.
            assert(network.evaluate_float(position) ==
                   network.evaluate_float(accumulator,
                                          position.side_to_move()));
            ++stats.positions;
        }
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

    // Integer inference (v1-quantized weights) at both widths: exact restore,
    // fast == reference, and agreement with the float path.
    // The 256 network takes the modular first layer, the 512 one (wider
    // halves) the chunked one.
    for (const std::size_t size : {std::size_t{256}, std::size_t{512}}) {
        auto parameters = random_quantized_parameters(size, nnue::kHiddenSize,
                                                      600, 3000, 23);
        assert(nnue::IntegerNetwork::build(parameters)->modular_halves ==
               (size == 256U));
        const auto quantized =
            nnue::NnueNetwork::from_parameters(std::move(parameters));
        assert(quantized.uses_integer_inference());
        assert(restore_is_exact(quantized));
        assert(refresh_cache_is_exact(quantized) > 100U);
        assert_restore_without_snapshot_falls_back(quantized);
        print_stats(size == 256U ? "integer_network_256" : "integer_network_512",
                    assert_fast_matches_reference(quantized, 1000));
        print_stats(size == 256U ? "integer_vs_float_256"
                                 : "integer_vs_float_512",
                    compare_integer_with_float(quantized, 1000));
    }
    {
        // Full-range linear1 weights force several int32 partial-sum chunks.
        auto parameters = random_quantized_parameters(512, 16, 600, 32767, 29);
        assert(!nnue::IntegerNetwork::build(parameters)->modular_halves);
        const auto full_range =
            nnue::NnueNetwork::from_parameters(std::move(parameters));
        assert(full_range.uses_integer_inference());
        print_stats("integer_network_full_range",
                    assert_fast_matches_reference(full_range, 500));
    }
    {
        // Half sums past INT32_MAX recovered from their value mod 2^32.
        auto parameters = wrapping_parameters();
        assert(nnue::IntegerNetwork::build(parameters)->modular_halves);
        const auto wrapping =
            nnue::NnueNetwork::from_parameters(std::move(parameters));
        print_stats("integer_network_wrapping",
                    assert_fast_matches_reference(wrapping, 500));
    }
    {
        // A value off the int16 grid keeps the float path.
        auto parameters = random_quantized_parameters(16, 8, 600, 3000, 31);
        parameters.linear1[3] += 1.0e-6F;
        assert(!nnue::NnueNetwork::from_parameters(std::move(parameters))
                    .uses_integer_inference());
    }

#ifdef NNUE_REAL_NETWORK_PATH
    const std::filesystem::path real_path(NNUE_REAL_NETWORK_PATH);
    if (std::filesystem::is_regular_file(real_path)) {
        const auto real_network = nnue::NnueNetwork::load(real_path);
        assert(real_network.uses_integer_inference());
        assert(restore_is_exact(real_network));
        print_stats("real_network",
                    assert_fast_matches_reference(real_network, 2000));
        print_stats("real_integer_vs_float",
                    compare_integer_with_float(real_network, 2000));
    } else {
        std::cout << "real_network\tskipped (absent: " << real_path.string()
                  << ")\n";
    }
#endif
    std::cout << "nnue_inference_equivalence\tpassed\n";
    return EXIT_SUCCESS;
}
