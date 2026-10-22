#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <optional>
#include <ostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <variant>
#include <vector>

#include "chess/fen.hpp"
#include "chess/movegen.hpp"
#include "eval/evaluator.hpp"
#include "nnue/accumulator.hpp"
#include "nnue/nnue.hpp"
#include "search/search.hpp"
#include "search_test_access.hpp"

namespace {

chess::Position position_from_fen(const char* fen) {
    const auto parsed = chess::parse_fen(fen);
    assert(std::holds_alternative<chess::Position>(parsed));
    return std::get<chess::Position>(parsed);
}

// The evaluator's search score for a network: centipawns, not runtime units.
eval::Score search_centipawns(const nnue::NnueNetwork& network,
                              const chess::Position& position) {
    return eval::nnue_centipawns(network.evaluate_float(position) /
                                 network.parameters().output_scale);
}

nnue::NetworkParameters fixed_parameters() {
    nnue::NetworkParameters parameters;
    parameters.accumulator_size = 4;
    parameters.hidden_size = 2;
    parameters.output_scale = 100.0F;
    parameters.white_bias.assign(parameters.accumulator_size, 0.0F);
    parameters.black_bias.assign(parameters.accumulator_size, 0.0F);
    const auto transformer_size =
        parameters.feature_count * parameters.accumulator_size;
    parameters.white_transformer.assign(transformer_size, 0.0F);
    parameters.black_transformer.assign(transformer_size, 0.0F);
    for (std::size_t feature = 0; feature < parameters.feature_count;
         ++feature) {
        parameters.white_transformer[feature * parameters.accumulator_size] =
            static_cast<float>((feature % 7U) + 1U) * 0.001F;
        parameters.black_transformer[feature * parameters.accumulator_size] =
            static_cast<float>((feature % 5U) + 1U) * 0.001F;
    }
    parameters.linear1.assign(
        parameters.hidden_size * parameters.accumulator_size * 2U, 0.0F);
    parameters.linear1[0] = 1.0F;
    parameters.linear1[parameters.accumulator_size] = 0.0F;
    parameters.linear1[parameters.accumulator_size * 2U] = 0.0F;
    parameters.linear1[parameters.accumulator_size * 3U] = 1.0F;
    parameters.linear1_bias.assign(parameters.hidden_size, 0.0F);
    parameters.linear2 = {1.0F, 0.0F, 0.0F, 1.0F};
    parameters.linear2_bias.assign(parameters.hidden_size, 0.0F);
    parameters.output = {1.0F, -1.0F};
    return parameters;
}

nnue::NetworkParameters alternate_parameters() {
    auto parameters = fixed_parameters();
    parameters.accumulator_size = 2;
    parameters.white_bias.assign(parameters.accumulator_size, 0.0F);
    parameters.black_bias.assign(parameters.accumulator_size, 0.0F);
    const auto transformer_size =
        parameters.feature_count * parameters.accumulator_size;
    parameters.white_transformer.assign(transformer_size, 0.0F);
    parameters.black_transformer.assign(transformer_size, 0.0F);
    parameters.linear1.assign(
        parameters.hidden_size * parameters.accumulator_size * 2U, 0.0F);
    parameters.linear2 = {1.0F, 0.0F, 0.0F, 1.0F};
    parameters.output = {0.0F, 0.0F};
    parameters.output_bias = 17.0F;
    return parameters;
}

void write_zero_values(std::ostream& output, const char* section,
                       std::size_t count) {
    output << section;
    for (std::size_t index = 0; index < count; ++index) {
        output << " 0";
    }
    output << '\n';
}

std::filesystem::path write_256_32_fixture() {
    const auto path = std::filesystem::temp_directory_path() /
                      "chess-engine-nnue-256-32-fixture.txt";
    std::ofstream output(path);
    assert(output.good());
    output << "chess-engine-nnue-f32-v1\n"
           << "feature_count 1\n"
           << "accumulator_size 256\n"
           << "hidden_size 32\n"
           << "output_scale 1\n";
    write_zero_values(output, "white_bias", 256);
    write_zero_values(output, "black_bias", 256);
    write_zero_values(output, "linear1", 32U * 256U * 2U);
    write_zero_values(output, "linear1_bias", 32);
    write_zero_values(output, "linear2", 32U * 32U);
    write_zero_values(output, "linear2_bias", 32);
    write_zero_values(output, "output", 32);
    output << "output_bias 0\nend\n";
    assert(output.good());
    return path;
}

chess::Move find_move(chess::Position& position, chess::Square from,
                      chess::Square to, chess::MoveFlag flag,
                      chess::PieceType promotion = chess::PieceType::None) {
    const auto moves = chess::generate_legal_moves(position);
    for (std::uint16_t index = 0; index < moves.size; ++index) {
        const auto& move = moves.moves[index];
        if (move.from == from && move.to == to && move.flag == flag &&
            move.promotion == promotion) {
            return move;
        }
    }
    assert(false);
    return {};
}

void assert_transition(const nnue::NnueNetwork& network,
                       const eval::Evaluator& evaluator,
                       chess::Position before, chess::Move move) {
    const auto original = before;
    nnue::Accumulator accumulator(network);
    accumulator.rebuild(before);
    chess::StateInfo state;
    chess::make_move(before, move, state);
    accumulator.update(before, move, state);

    assert(accumulator.equals_rebuild(before));
    assert(network.evaluate(accumulator, before.side_to_move()) ==
           network.evaluate(before));
    assert(evaluator.evaluate_fast(before, &accumulator) ==
           evaluator.evaluate_fast(before));

    chess::unmake_move(before, move, state);
    accumulator.restore(before, move, state);
    assert(before.fen() == original.fen());
    assert(accumulator.equals_rebuild(original));
    assert(network.evaluate(accumulator, original.side_to_move()) ==
           network.evaluate(original));
    assert(evaluator.evaluate_fast(original, &accumulator) ==
           evaluator.evaluate_fast(original));
}

std::uint64_t next_random(std::uint64_t& state) {
    state ^= state << 7U;
    state ^= state >> 9U;
    return state;
}

void assert_randomized_transitions(const nnue::NnueNetwork& network,
                                   const eval::Evaluator& evaluator) {
    const auto original = chess::Position::startpos();
    auto position = original;
    nnue::Accumulator accumulator(network);
    accumulator.rebuild(position);
    std::array<chess::Move, 64> moves{};
    std::array<chess::StateInfo, 64> states{};
    std::uint64_t random = 0x9e3779b97f4a7c15ULL;
    std::size_t plies = 0;
    for (; plies < moves.size(); ++plies) {
        const auto legal = chess::generate_legal_moves(position);
        if (legal.size == 0U) {
            break;
        }
        moves[plies] = legal.moves[static_cast<std::uint16_t>(
            next_random(random) % static_cast<std::uint64_t>(legal.size))];
        chess::make_move(position, moves[plies], states[plies]);
        accumulator.update(position, moves[plies], states[plies]);
        assert(accumulator.equals_rebuild(position));
        assert(evaluator.evaluate_fast(position, &accumulator) ==
               evaluator.evaluate_fast(position));
    }
    while (plies != 0U) {
        --plies;
        chess::unmake_move(position, moves[plies], states[plies]);
        accumulator.restore(position, moves[plies], states[plies]);
        assert(accumulator.equals_rebuild(position));
    }
    assert(position.fen() == original.fen());
    assert(accumulator.equals_rebuild(original));
}

bool same_move(const chess::Move& lhs, const chess::Move& rhs) {
    return lhs.from == rhs.from && lhs.to == rhs.to &&
           lhs.promotion == rhs.promotion && lhs.flag == rhs.flag;
}

void assert_search_matches_rebuild(const eval::Evaluator& evaluator,
                                   const chess::Position& position, int depth,
                                   bool require_null_move_cutoff = false) {
    search::SearchLimits limits;
    limits.depth = depth;

    search::SearchStorage incremental;
    incremental.set_position(position);
    incremental.set_evaluator(&evaluator);
    search::search(incremental, limits);

    search::SearchStorage rebuild;
    rebuild.set_position(position);
    rebuild.set_evaluator(&evaluator);
    search::nnue_test_access::SearchStorageAccess::set_nnue_rebuild_reference(
        rebuild, true);
    search::search(rebuild, limits);

    assert(incremental.result().depth == rebuild.result().depth);
    assert(incremental.result().score == rebuild.result().score);
    assert(same_move(incremental.result().best_move,
                     rebuild.result().best_move));
    assert(incremental.result().nodes != 0U);
    assert(rebuild.result().nodes != 0U);
    assert(incremental.result().null_move_cutoffs ==
           rebuild.result().null_move_cutoffs);
    if (require_null_move_cutoff) {
        assert(incremental.result().null_move_cutoffs != 0U);
    }
}

void assert_nnue_scores_reach_search_in_centipawns() {
    // Teacher targets are tanh(cp / 800); the evaluator must invert that.
    assert(eval::nnue_centipawns(0.0F) == 0);
    assert(std::abs(eval::nnue_centipawns(
               static_cast<float>(std::tanh(900.0 / 800.0))) - 900) <= 1);
    assert(std::abs(eval::nnue_centipawns(
               static_cast<float>(-std::tanh(100.0 / 800.0))) + 100) <= 1);
    assert(eval::nnue_centipawns(1.0F) == eval::kNormalEvaluationLimit);
    assert(eval::nnue_centipawns(-1.0F) == -eval::kNormalEvaluationLimit);
    assert(eval::nnue_centipawns(0.9999999F) <= eval::kNormalEvaluationLimit);

    const auto network = std::make_shared<const nnue::NnueNetwork>(
        nnue::NnueNetwork::from_parameters(fixed_parameters()));
    const eval::Evaluator evaluator(network);
    const auto position = position_from_fen("4k3/8/8/8/8/8/8/3QK3 w - - 0 1");
    const float normalized =
        network->evaluate_float(position) / network->parameters().output_scale;
    assert(normalized != 0.0F);
    assert(evaluator.evaluate(position) == eval::nnue_centipawns(normalized));
    assert(evaluator.evaluate_runtime_units(position) ==
           network->evaluate(position));

    auto accumulator = evaluator.make_accumulator();
    accumulator.rebuild(position);
    assert(evaluator.evaluate_fast(position, &accumulator) ==
           evaluator.evaluate(position));
}

void assert_runtime_draws_and_score_bounds() {
    auto parameters = fixed_parameters();
    parameters.output_bias = 40000.0F;
    const auto network = std::make_shared<const nnue::NnueNetwork>(
        nnue::NnueNetwork::from_parameters(std::move(parameters)));
    eval::Evaluator evaluator(network);
    const auto start = chess::Position::startpos();
    assert(evaluator.evaluate(start) == eval::kNormalEvaluationLimit);
    auto negative_parameters = fixed_parameters();
    negative_parameters.output_bias = -40000.0F;
    const eval::Evaluator negative(std::make_shared<const nnue::NnueNetwork>(
        nnue::NnueNetwork::from_parameters(std::move(negative_parameters))));
    assert(negative.evaluate(start) == -eval::kNormalEvaluationLimit);

    for (const char* fen : {
             "4k3/8/8/8/8/8/8/4K3 w - - 0 1",
             "4k3/8/8/8/8/8/8/3BK3 w - - 0 1",
             "4k3/8/8/3b4/8/8/2B5/4K3 w - - 0 1",
             "4k3/8/8/8/8/8/8/R3K3 w - - 100 1",
             "7k/6Q1/6K1/8/8/8/8/8 b - - 0 1",
             "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1",
         }) {
        const auto position = position_from_fen(fen);
        assert(evaluator.evaluate(position) == eval::evaluate_classical(position));
    }
    assert(eval::is_insufficient_material(position_from_fen(
        "4k3/8/8/3b4/8/8/2B5/4K3 w - - 0 1")));
    assert(!eval::is_insufficient_material(position_from_fen(
        "4k3/8/8/4b3/8/8/2B5/4K3 w - - 0 1")));

    search::SearchLimits limits;
    limits.depth = 1;
    search::SearchStorage storage;
    storage.set_position(position_from_fen("4k3/8/8/8/8/8/8/4K3 w - - 0 1"));
    storage.set_evaluator(&evaluator);
    search::search(storage, limits);
    assert(storage.result().score == 0);

    auto repeated = start;
    for (const auto [from, to] : std::array<std::pair<chess::Square,
                                                    chess::Square>, 8>{{
             {chess::make_square(6, 0), chess::make_square(5, 2)},
             {chess::make_square(6, 7), chess::make_square(5, 5)},
             {chess::make_square(5, 2), chess::make_square(6, 0)},
             {chess::make_square(5, 5), chess::make_square(6, 7)},
             {chess::make_square(6, 0), chess::make_square(5, 2)},
             {chess::make_square(6, 7), chess::make_square(5, 5)},
             {chess::make_square(5, 2), chess::make_square(6, 0)},
             {chess::make_square(5, 5), chess::make_square(6, 7)},
         }}) {
        const auto move = find_move(repeated, from, to, chess::MoveFlag::Quiet);
        chess::StateInfo state;
        chess::make_move(repeated, move, state);
    }
    assert(evaluator.evaluate(repeated) == 0);
    search::SearchStorage repetition_storage;
    repetition_storage.set_position(repeated);
    repetition_storage.set_evaluator(&evaluator);
    search::search(repetition_storage, limits);
    assert(repetition_storage.result().score == 0);
}

void assert_parameter_validation() {
    // Widths above the supported maximum (512) are rejected even when every
    // vector matches the declared width.
    auto invalid = fixed_parameters();
    invalid.accumulator_size = nnue::kMaxAccumulatorSize + 1U;
    invalid.white_bias.assign(invalid.accumulator_size, 0.0F);
    invalid.black_bias.assign(invalid.accumulator_size, 0.0F);
    invalid.white_transformer.assign(
        invalid.feature_count * invalid.accumulator_size, 0.0F);
    invalid.black_transformer.assign(
        invalid.feature_count * invalid.accumulator_size, 0.0F);
    invalid.linear1.assign(
        invalid.hidden_size * invalid.accumulator_size * 2U, 0.0F);
    bool rejected = false;
    try {
        (void)nnue::NnueNetwork::from_parameters(std::move(invalid));
    } catch (const std::invalid_argument& error) {
        rejected = std::string(error.what()).find("exceed") !=
                   std::string::npos;
    }
    assert(rejected);

    invalid = fixed_parameters();
    invalid.feature_count /= 2U;
    invalid.white_transformer.resize(invalid.feature_count *
                                     invalid.accumulator_size);
    invalid.black_transformer.resize(invalid.feature_count *
                                     invalid.accumulator_size);
    rejected = false;
    try {
        (void)nnue::NnueNetwork::from_parameters(std::move(invalid));
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    assert(rejected);

    invalid = fixed_parameters();
    invalid.output[0] = std::numeric_limits<float>::infinity();
    rejected = false;
    try {
        (void)nnue::NnueNetwork::from_parameters(std::move(invalid));
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    assert(rejected);

    auto supported = fixed_parameters();
    supported.hidden_size = 4;
    supported.linear1.assign(4U * supported.accumulator_size * 2U, 0.0F);
    supported.linear1_bias.assign(4U, 0.0F);
    supported.linear2.assign(16U, 0.0F);
    supported.linear2_bias.assign(4U, 0.0F);
    supported.output.assign(4U, 0.0F);
    assert(nnue::NnueNetwork::from_parameters(std::move(supported))
               .evaluate(chess::Position::startpos()) == 0);

    supported = fixed_parameters();
    supported.accumulator_size = 64;
    supported.hidden_size = 16;
    supported.white_bias.assign(64U, 0.0F);
    supported.black_bias.assign(64U, 0.0F);
    const auto transformer_size = supported.feature_count * 64U;
    supported.white_transformer.assign(transformer_size, 0.0F);
    supported.black_transformer.assign(transformer_size, 0.0F);
    supported.linear1.assign(16U * 64U * 2U, 0.0F);
    supported.linear1_bias.assign(16U, 0.0F);
    supported.linear2.assign(16U * 16U, 0.0F);
    supported.linear2_bias.assign(16U, 0.0F);
    supported.output.assign(16U, 0.0F);
    const auto valid_64_16 = nnue::NnueNetwork::from_parameters(
        std::move(supported));
    assert(valid_64_16.evaluate(chess::Position::startpos()) == 0);

    const auto fixture_path = write_256_32_fixture();
    const auto valid_256_32 = nnue::NnueNetwork::load(fixture_path);
    assert(valid_256_32.evaluate(position_from_fen(
        "4k3/8/8/8/8/8/8/4K3 w - - 0 1")) == 0);
    std::filesystem::remove(fixture_path);

    auto unsafe = fixed_parameters();
    unsafe.output_bias = std::numeric_limits<float>::max();
    unsafe.output_scale = 2.0F;
    eval::Evaluator fallback(std::make_shared<const nnue::NnueNetwork>(
        nnue::NnueNetwork::from_parameters(std::move(unsafe))));
    assert(fallback.evaluate(chess::Position::startpos()) ==
           eval::evaluate_classical(chess::Position::startpos()));
}

void assert_search_storage_invalidates_replaced_network() {
    auto first_parameters = fixed_parameters();
    first_parameters.output_bias = 37.0F;
    auto second_parameters = fixed_parameters();
    second_parameters.output_bias = -21.0F;
    eval::Evaluator evaluator;
    const auto position = chess::Position::startpos();
    search::SearchLimits limits;
    limits.depth = 4;

    search::SearchStorage reused;
    reused.set_position(position);
    reused.set_evaluator(&evaluator);
    search::search(reused, limits);

    const auto assert_matches_fresh = [&] {
        search::SearchStorage fresh;
        fresh.set_position(position);
        fresh.set_evaluator(&evaluator);
        search::search(fresh, limits);
        assert(reused.result().score == fresh.result().score);
        assert(same_move(reused.result().best_move, fresh.result().best_move));
    };

    evaluator.set_nnue(std::make_shared<const nnue::NnueNetwork>(
        nnue::NnueNetwork::from_parameters(std::move(first_parameters))));
    search::search(reused, limits);
    assert_matches_fresh();

    evaluator.set_nnue(std::make_shared<const nnue::NnueNetwork>(
        nnue::NnueNetwork::from_parameters(std::move(second_parameters))));
    search::search(reused, limits);
    assert_matches_fresh();

    evaluator.clear_nnue();
    search::search(reused, limits);
    assert_matches_fresh();

    auto assigned_parameters = fixed_parameters();
    assigned_parameters.output_bias = 123.0F;
    eval::Evaluator assigned(std::make_shared<const nnue::NnueNetwork>(
        nnue::NnueNetwork::from_parameters(std::move(assigned_parameters))));
    evaluator = std::move(assigned);
    search::search(reused, limits);
    assert_matches_fresh();

    evaluator.clear_nnue();
    search::search(reused, limits);
    auto copy_parameters = fixed_parameters();
    copy_parameters.output_bias = -123.0F;
    const eval::Evaluator copy_source(std::make_shared<const nnue::NnueNetwork>(
        nnue::NnueNetwork::from_parameters(std::move(copy_parameters))));
    evaluator = copy_source;
    search::search(reused, limits);
    assert_matches_fresh();

    std::vector<search::SearchResult> controller_results;
    search::SearchController controller([&](const search::SearchResult& result) {
        controller_results.push_back(result);
    });
    controller.set_evaluator(&evaluator);
    controller.start(position, limits);
    controller.wait();
    evaluator.set_nnue(std::make_shared<const nnue::NnueNetwork>(
        nnue::NnueNetwork::from_parameters(fixed_parameters())));
    controller.set_evaluator(&evaluator);
    controller.start(position, limits);
    controller.wait();
    std::optional<search::SearchResult> fresh_result;
    search::SearchController fresh_controller(
        [&](const search::SearchResult& result) { fresh_result = result; });
    fresh_controller.set_evaluator(&evaluator);
    fresh_controller.start(position, limits);
    fresh_controller.wait();
    assert(controller_results.size() == 2U);
    assert(fresh_result.has_value());
    assert(controller_results[1].score == fresh_result->score);
    assert(same_move(controller_results[1].best_move,
                     fresh_result->best_move));
}

void assert_network_compatibility(
    const std::shared_ptr<const nnue::NnueNetwork>& network) {
    const auto alternate = std::make_shared<const nnue::NnueNetwork>(
        nnue::NnueNetwork::from_parameters(alternate_parameters()));
    const auto position = chess::Position::startpos();
    eval::Evaluator evaluator(network);
    auto accumulator = evaluator.make_accumulator();
    accumulator.rebuild(position);

    assert(evaluator.evaluate_fast(position, &accumulator) ==
           search_centipawns(*network, position));

    bool rejected = false;
    try {
        (void)alternate->evaluate(accumulator, position.side_to_move());
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    assert(rejected);

    const auto copied = std::make_shared<const nnue::NnueNetwork>(*network);
    rejected = false;
    try {
        (void)copied->evaluate(accumulator, position.side_to_move());
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    assert(rejected);

    evaluator.set_nnue(alternate);
    assert(evaluator.evaluate_fast(position, &accumulator) ==
           search_centipawns(*alternate, position));

    evaluator.clear_nnue();
    assert(evaluator.evaluate_fast(position, &accumulator) ==
           eval::evaluate_classical_fast(position));

    evaluator.set_nnue(network);
    assert(evaluator.evaluate_fast(position, &accumulator) ==
           search_centipawns(*network, position));
}

void assert_expired_accumulator_rejects_update() {
    const auto position = chess::Position::startpos();
    std::optional<nnue::Accumulator> accumulator;
    {
        auto temporary = nnue::NnueNetwork::from_parameters(fixed_parameters());
        accumulator.emplace(temporary);
        accumulator->rebuild(position);
    }

    auto after = position;
    const auto move = find_move(after, chess::make_square(4, 1),
                                chess::make_square(4, 3),
                                chess::MoveFlag::Quiet);
    chess::StateInfo state;
    chess::make_move(after, move, state);
    bool rejected = false;
    try {
        accumulator->update(after, move, state);
    } catch (const std::logic_error&) {
        rejected = true;
    }
    assert(rejected);
}

void assert_moved_accumulator_is_rejected(
    nnue::Accumulator& accumulator, const nnue::NnueNetwork& network) {
    const auto position = chess::Position::startpos();
    assert(!accumulator.is_compatible(network));

    bool rejected = false;
    try {
        (void)network.evaluate(accumulator, position.side_to_move());
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    assert(rejected);

    rejected = false;
    try {
        accumulator.rebuild(position);
    } catch (const std::logic_error&) {
        rejected = true;
    }
    assert(rejected);

    auto after = position;
    const auto move = find_move(after, chess::make_square(4, 1),
                                chess::make_square(4, 3),
                                chess::MoveFlag::Quiet);
    chess::StateInfo state;
    chess::make_move(after, move, state);
    rejected = false;
    try {
        accumulator.update(after, move, state);
    } catch (const std::logic_error&) {
        rejected = true;
    }
    assert(rejected);
}

void assert_moved_network_invalidates_accumulators() {
    const auto position = chess::Position::startpos();
    auto source = nnue::NnueNetwork::from_parameters(fixed_parameters());
    nnue::Accumulator constructed_accumulator(source);
    constructed_accumulator.rebuild(position);
    auto constructed_destination = std::move(source);
    assert_moved_accumulator_is_rejected(constructed_accumulator,
                                         constructed_destination);

    auto assigned_source = nnue::NnueNetwork::from_parameters(fixed_parameters());
    nnue::Accumulator assigned_accumulator(assigned_source);
    assigned_accumulator.rebuild(position);
    auto assigned_destination =
        nnue::NnueNetwork::from_parameters(alternate_parameters());
    assigned_destination = std::move(assigned_source);
    assert_moved_accumulator_is_rejected(assigned_accumulator,
                                         assigned_destination);
}

bool is_legal_root_move(const chess::Position& position, chess::Move move) {
    const auto moves = chess::generate_legal_moves(position);
    for (std::uint16_t index = 0; index < moves.size; ++index) {
        if (same_move(moves.moves[index], move)) {
            return true;
        }
    }
    return false;
}

// S30-08: insufficient material is an exact draw at the root even when a
// tiny node/time/stop limit ends the search before any child is searched.
void assert_root_insufficient_material_under_tiny_limits() {
    auto parameters = fixed_parameters();
    parameters.output_bias = 37.0F;
    const eval::Evaluator evaluator(std::make_shared<const nnue::NnueNetwork>(
        nnue::NnueNetwork::from_parameters(std::move(parameters))));
    std::atomic<bool> stopped{true};
    for (const char* fen : {
             "4k3/8/8/8/8/8/8/4K3 w - - 0 1",
             "4k3/8/8/8/8/8/8/3BK3 w - - 0 1",
             "4k3/8/8/8/8/8/8/3NK3 b - - 0 1",
             "4k3/8/8/3b4/8/8/2B5/4K3 w - - 0 1",
         }) {
        const auto position = position_from_fen(fen);
        assert(evaluator.evaluate_fast(position) != 0);
        search::SearchLimits node_limit;
        node_limit.nodes = 1;
        search::SearchLimits time_limit;
        time_limit.move_time = std::chrono::milliseconds(0);
        search::SearchLimits stop_limit;
        stop_limit.infinite = true;
        stop_limit.stop = &stopped;
        for (const auto& limits : {node_limit, time_limit, stop_limit}) {
            search::SearchStorage storage;
            storage.set_position(position);
            storage.set_evaluator(&evaluator);
            search::search(storage, limits);
            assert(storage.result().score == 0);
            assert(storage.result().depth == 0);
            assert(is_legal_root_move(position, storage.result().best_move));
        }
    }

    // Infinite UCI searches still wait for stop after an internal draw.
    std::optional<search::SearchResult> reported;
    search::SearchController controller(
        [&](const search::SearchResult& result) { reported = result; });
    controller.set_evaluator(&evaluator);
    search::SearchLimits infinite;
    infinite.infinite = true;
    const auto bare_kings = position_from_fen("4k3/8/8/8/8/8/8/4K3 w - - 0 1");
    controller.start(bare_kings, infinite);
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    assert(controller.searching());
    controller.request_stop();
    controller.wait();
    assert(reported.has_value() && reported->score == 0);
    assert(is_legal_root_move(bare_kings, reported->best_move));
}

// S30-09: replacing an installed network in place through a mutable alias
// must not reuse TT scores computed with its old contents.
void assert_in_place_network_replacement_invalidates_tt() {
    auto first_parameters = fixed_parameters();
    first_parameters.output_bias = 37.0F;
    auto scaled_parameters = fixed_parameters();
    scaled_parameters.output_scale *= 7.0F;
    auto mutable_network = std::make_shared<nnue::NnueNetwork>(
        nnue::NnueNetwork::from_parameters(first_parameters));
    eval::Evaluator evaluator(mutable_network);
    const auto position = position_from_fen(
        "r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 1");
    search::SearchLimits limits;
    limits.depth = 4;

    search::SearchStorage reused;
    reused.set_position(position);
    reused.set_evaluator(&evaluator);
    search::search(reused, limits);
    const auto first_result = reused.result();

    const auto assert_matches_fresh = [&] {
        search::SearchStorage fresh;
        fresh.set_position(position);
        fresh.set_evaluator(&evaluator);
        search::search(fresh, limits);
        assert(reused.result().score == fresh.result().score);
        assert(same_move(reused.result().best_move, fresh.result().best_move));
        assert(reused.result().nodes == fresh.result().nodes);
    };

    auto revision = evaluator.network_revision();
    const auto generation = evaluator.generation();
    *mutable_network = nnue::NnueNetwork::from_parameters(scaled_parameters);
    assert(evaluator.network_revision() != revision);
    assert(evaluator.generation() == generation);
    search::search(reused, limits);
    assert_matches_fresh();
    assert(reused.result().score != first_result.score);

    revision = evaluator.network_revision();
    const auto copy_source = nnue::NnueNetwork::from_parameters(first_parameters);
    *mutable_network = copy_source;
    assert(evaluator.network_revision() != revision);
    search::search(reused, limits);
    assert_matches_fresh();
    assert(reused.result().score == first_result.score);

    revision = evaluator.network_revision();
    *mutable_network = nnue::NnueNetwork::from_parameters(alternate_parameters());
    assert(evaluator.network_revision() != revision);
    search::search(reused, limits);
    assert_matches_fresh();

    revision = evaluator.network_revision();
    auto moved_from = nnue::NnueNetwork::from_parameters(scaled_parameters);
    *mutable_network = std::move(moved_from);
    assert(evaluator.network_revision() != revision);
    search::search(reused, limits);
    assert_matches_fresh();

    std::vector<search::SearchResult> controller_results;
    search::SearchController controller([&](const search::SearchResult& result) {
        controller_results.push_back(result);
    });
    controller.set_evaluator(&evaluator);
    controller.start(position, limits);
    controller.wait();
    *mutable_network = nnue::NnueNetwork::from_parameters(first_parameters);
    controller.start(position, limits);
    controller.wait();
    std::optional<search::SearchResult> fresh_result;
    search::SearchController fresh_controller(
        [&](const search::SearchResult& result) { fresh_result = result; });
    fresh_controller.set_evaluator(&evaluator);
    fresh_controller.start(position, limits);
    fresh_controller.wait();
    assert(controller_results.size() == 2U && fresh_result.has_value());
    assert(controller_results[1].score == fresh_result->score);
    assert(controller_results[1].score == first_result.score);
    assert(same_move(controller_results[1].best_move,
                     fresh_result->best_move));
}

// Overflows during inference only when a queen is on the board.
nnue::NetworkParameters queen_failure_parameters() {
    auto parameters = fixed_parameters();
    const auto width = parameters.accumulator_size;
    for (chess::Square king = 0; king < 64U; ++king) {
        for (int relative = 0; relative < 2; ++relative) {
            for (chess::Square square = 0; square < 64U; ++square) {
                const auto index = nnue::feature_index(
                    king, relative, chess::PieceType::Queen, square);
                parameters.white_transformer[index * width + 3U] = 1.0F;
                parameters.black_transformer[index * width + 3U] = 1.0F;
            }
        }
    }
    std::fill(parameters.linear1.begin(),
              parameters.linear1.begin() + static_cast<std::ptrdiff_t>(width * 2U),
              0.0F);
    parameters.linear1[3] = 1.0F;
    parameters.linear1[width + 3U] = 1.0F;
    parameters.output = {std::numeric_limits<float>::max(), -1.0F};
    return parameters;
}

// S30-07: non-finite inference falls back safely, is reported, and the failed
// session stays classical so cached scores never mix evaluator contracts.
void assert_runtime_fallback_is_reported_and_sticky() {
    auto unsafe = fixed_parameters();
    unsafe.output_bias = std::numeric_limits<float>::max();
    unsafe.output_scale = 2.0F;
    eval::Evaluator everywhere(std::make_shared<const nnue::NnueNetwork>(
        nnue::NnueNetwork::from_parameters(std::move(unsafe))));
    const auto start = chess::Position::startpos();
    assert(std::string(everywhere.active_backend()) == "nnue");
    assert(!everywhere.nnue_failed() && everywhere.fallback_count() == 0U);
    assert(everywhere.evaluate(start) == eval::evaluate_classical(start));
    assert(everywhere.uses_nnue() && everywhere.nnue_failed());
    assert(std::string(everywhere.active_backend()) == "classical_fallback");
    assert(everywhere.fallback_count() == 1U);
    assert(everywhere.failure_reason().find("non-finite") != std::string::npos);
    const eval::Evaluator copied(everywhere);
    assert(copied.nnue_failed() && copied.fallback_count() == 1U);
    (void)everywhere.evaluate(start);
    assert(everywhere.fallback_count() == 2U);

    // Search over a failing session completes with a legal move.
    search::SearchLimits limits;
    limits.depth = 3;
    search::SearchStorage everywhere_storage;
    everywhere_storage.set_position(start);
    everywhere_storage.set_evaluator(&everywhere);
    search::search(everywhere_storage, limits);
    assert(everywhere_storage.result().depth == 3);
    assert(is_legal_root_move(start, everywhere_storage.result().best_move));

    // A new session clears the failure state.
    everywhere.set_nnue(std::make_shared<const nnue::NnueNetwork>(
        nnue::NnueNetwork::from_parameters(fixed_parameters())));
    assert(!everywhere.nnue_failed() && everywhere.fallback_count() == 0U);
    assert(everywhere.failure_reason().empty());
    everywhere.clear_nnue();
    assert(std::string(everywhere.active_backend()) == "classical");

    // Position-specific failure in direct evaluation is sticky.
    const auto network = std::make_shared<const nnue::NnueNetwork>(
        nnue::NnueNetwork::from_parameters(queen_failure_parameters()));
    eval::Evaluator queen(network);
    const auto quiet = position_from_fen("4k3/p7/8/8/8/8/P7/4K3 w - - 0 1");
    const auto with_queen = position_from_fen("4k3/p7/8/8/8/8/P7/3QK3 w - - 0 1");
    const auto nnue_quiet = eval::nnue_centipawns(
        network->evaluate_float(quiet) / network->parameters().output_scale);
    assert(queen.evaluate(quiet) == nnue_quiet);
    assert(nnue_quiet != eval::evaluate_classical(quiet));
    assert(!queen.nnue_failed());
    assert(queen.evaluate(with_queen) == eval::evaluate_classical(with_queen));
    assert(queen.nnue_failed() && queen.fallback_count() == 1U);
    assert(queen.evaluate(quiet) == eval::evaluate_classical(quiet));
    assert(queen.fallback_count() == 2U);

    // Position-specific failure during search: the promotion line creates a
    // queen. After failing, the session must search exactly like classical
    // evaluation with a cleared TT, both on reuse and in fresh storage.
    const auto promotion = position_from_fen("4k3/P7/8/8/8/8/7p/4K3 w - - 0 1");
    eval::Evaluator search_queen(network);
    search::SearchStorage failing;
    failing.set_evaluator(&search_queen);
    // Prime the TT with healthy NNUE-contract entries for a queenless root.
    failing.set_position(quiet);
    search::search(failing, limits);
    assert(!search_queen.nnue_failed());
    failing.set_position(promotion);
    search::search(failing, limits);
    assert(search_queen.nnue_failed());
    assert(search_queen.fallback_count() > 0U);
    assert(is_legal_root_move(promotion, failing.result().best_move));

    const eval::Evaluator classical;
    // Reused storage keeps classical-contract entries written after the
    // failure, so node counts may differ where those trees overlap.
    const auto assert_classical_contract = [&](const chess::Position& root,
                                               search::SearchStorage& reused,
                                               bool compare_nodes) {
        search::SearchStorage reference;
        reference.set_position(root);
        reference.set_evaluator(&classical);
        search::search(reference, limits);
        reused.set_position(root);
        // Quiet-move history persists across searches by design; this check
        // is about the TT/evaluator contract, so compare equal ordering
        // state. (The failure itself already cleared it for the first call.)
        if (!compare_nodes) {
            reused.clear_history();
        }
        search::search(reused, limits);
        assert(reused.result().score == reference.result().score);
        assert(same_move(reused.result().best_move,
                         reference.result().best_move));
        assert(!compare_nodes ||
               reused.result().nodes == reference.result().nodes);
    };
    // The quiet and promotion trees share no positions, so once the failure
    // dropped the primed NNUE entries this reuse must match a fresh table.
    assert_classical_contract(quiet, failing, true);
    assert_classical_contract(promotion, failing, false);
    search::SearchStorage fresh_failed;
    fresh_failed.set_evaluator(&search_queen);
    assert_classical_contract(promotion, fresh_failed, true);
    assert_classical_contract(quiet, fresh_failed, false);
}

}  // namespace

int main() {
    assert_nnue_scores_reach_search_in_centipawns();
    assert_runtime_draws_and_score_bounds();
    assert_parameter_validation();
    assert_search_storage_invalidates_replaced_network();
    assert_root_insufficient_material_under_tiny_limits();
    assert_in_place_network_replacement_invalidates_tt();
    assert_runtime_fallback_is_reported_and_sticky();
    const auto network = std::make_shared<const nnue::NnueNetwork>(
        nnue::NnueNetwork::from_parameters(fixed_parameters()));
    const eval::Evaluator evaluator(network);

    auto quiet = chess::Position::startpos();
    assert_transition(*network, evaluator, quiet,
                      find_move(quiet, chess::make_square(4, 1),
                                chess::make_square(4, 3),
                                chess::MoveFlag::Quiet));

    auto capture = position_from_fen("4k3/8/8/3p4/4P3/8/8/4K3 w - - 0 1");
    assert_transition(*network, evaluator, capture,
                      find_move(capture, chess::make_square(4, 3),
                                chess::make_square(3, 4),
                                chess::MoveFlag::Capture));

    auto promotion = position_from_fen("4k3/P7/8/8/8/8/8/4K3 w - - 0 1");
    assert_transition(*network, evaluator, promotion,
                      find_move(promotion, chess::make_square(0, 6),
                                chess::make_square(0, 7),
                                chess::MoveFlag::Promotion,
                                chess::PieceType::Queen));

    auto castling = position_from_fen("4k2r/8/8/8/8/8/8/R3K2R w KQk - 0 1");
    assert_transition(*network, evaluator, castling,
                      find_move(castling, chess::make_square(4, 0),
                                chess::make_square(6, 0),
                                chess::MoveFlag::Castle));

    auto en_passant = position_from_fen(
        "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1");
    assert_transition(*network, evaluator, en_passant,
                      find_move(en_passant, chess::make_square(4, 4),
                                chess::make_square(3, 5),
                                chess::MoveFlag::EnPassant));

    auto king_move = position_from_fen("4k3/8/8/8/8/8/8/4K3 w - - 0 1");
    assert_transition(*network, evaluator, king_move,
                      find_move(king_move, chess::make_square(4, 0),
                                chess::make_square(4, 1),
                                chess::MoveFlag::Quiet));

    auto null_position = chess::Position::startpos();
    nnue::Accumulator null_accumulator(*network);
    null_accumulator.rebuild(null_position);
    null_position.set_side_to_move(chess::Color::Black);
    assert(null_accumulator.equals_rebuild(null_position));
    assert(network->evaluate(null_accumulator, null_position.side_to_move()) ==
           network->evaluate(null_position));

    assert_randomized_transitions(*network, evaluator);
    assert_network_compatibility(network);
    assert_expired_accumulator_rejects_update();
    assert_moved_network_invalidates_accumulators();

    assert_search_matches_rebuild(evaluator, chess::Position::startpos(), 3);

    const auto middlegame = position_from_fen(
        "r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 1");
    assert_search_matches_rebuild(evaluator, middlegame, 4, true);

    const auto forcing_capture = position_from_fen(
        "3q3k/8/8/8/8/8/8/3RK3 w - - 0 1");
    assert_search_matches_rebuild(evaluator, forcing_capture, 3);
}
