#include <array>
#include <cassert>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>
#include <variant>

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

void assert_network_compatibility(
    const std::shared_ptr<const nnue::NnueNetwork>& network) {
    const auto alternate = std::make_shared<const nnue::NnueNetwork>(
        nnue::NnueNetwork::from_parameters(alternate_parameters()));
    const auto position = chess::Position::startpos();
    eval::Evaluator evaluator(network);
    auto accumulator = evaluator.make_accumulator();
    accumulator.rebuild(position);

    assert(evaluator.evaluate_fast(position, &accumulator) ==
           network->evaluate(position));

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
           alternate->evaluate(position));

    evaluator.clear_nnue();
    assert(evaluator.evaluate_fast(position, &accumulator) ==
           eval::evaluate_classical_fast(position));

    evaluator.set_nnue(network);
    assert(evaluator.evaluate_fast(position, &accumulator) ==
           network->evaluate(position));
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

}  // namespace

int main() {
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
