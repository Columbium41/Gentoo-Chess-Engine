#include <cassert>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <string>
#include <variant>

#include "chess/fen.hpp"
#include "chess/movegen.hpp"
#include "nnue/accumulator.hpp"
#include "nnue/nnue.hpp"

namespace {

std::filesystem::path write_golden_weights() {
    const auto path = std::filesystem::temp_directory_path() /
                      "chess_engine_nnue_golden.nnuef32";
    std::ofstream output(path);
    assert(output.good());
    output << "chess-engine-nnue-f32-v1\n"
           << "feature_count 40960\n"
           << "accumulator_size 4\n"
           << "hidden_size 2\n"
           << "output_scale 1\n"
           << "white_bias 0 0 0 0\n"
           << "black_bias 0 0 0 0\n"
           << "white_feature 2572 1 0 0 0\n"
           << "black_feature 2572 0 1 0 0\n"
           << "linear1 1 0 0 0 0 0 0 0 0 1 0 0 0 0 0 0\n"
           << "linear1_bias 0 0\n"
           << "linear2 1 0 0 1\n"
           << "linear2_bias 0 0\n"
           << "output 1 2\n"
           << "output_bias 0\n"
           << "end\n";
    assert(output.good());
    return path;
}

chess::Position position_from_fen(const char* fen) {
    const auto result = chess::parse_fen(fen);
    assert(std::holds_alternative<chess::Position>(result));
    return std::get<chess::Position>(result);
}

chess::Move find_move(chess::Position& position, chess::Square from,
                      chess::Square to, chess::MoveFlag flag) {
    const auto moves = chess::generate_legal_moves(position);
    for (std::uint16_t index = 0; index < moves.size; ++index) {
        const auto& move = moves.moves[index];
        if (move.from == from && move.to == to && move.flag == flag) {
            return move;
        }
    }
    assert(false);
    return {};
}

void assert_incremental_update(nnue::Accumulator& accumulator,
                               chess::Position before, chess::Move move) {
    chess::Position after = before;
    chess::StateInfo state;
    chess::make_move(after, move, state);
    accumulator.update(before, move, after);
    assert(accumulator.equals_rebuild(after));

    const auto made = after;
    chess::unmake_move(after, move, state);
    accumulator.update(made, move, after);
    assert(after.fen() == before.fen());
    assert(accumulator.equals_rebuild(after));
}

}  // namespace

int main() {
    const auto weights = write_golden_weights();
    const auto network = nnue::NnueNetwork::load(weights);

    const auto start = chess::Position::startpos();
    assert(nnue::feature_index(4, 0, chess::PieceType::Pawn, 12) == 2572);
    assert(nnue::feature_index(4, 1, chess::PieceType::Pawn, 52) == 2932);
    assert(std::fabs(network.evaluate_float(start) - 1.0F) < 1.0e-6F);
    assert(network.evaluate(start) == 1);

    auto black_to_move = start;
    black_to_move.set_side_to_move(chess::Color::Black);
    assert(std::fabs(network.evaluate_float(black_to_move) - 2.0F) <
           1.0e-6F);

    auto accumulator = nnue::Accumulator(network);
    accumulator.rebuild(start);
    assert(accumulator.equals_rebuild(start));
    assert(accumulator.values(chess::Color::White)[0] == 1.0F);
    assert(accumulator.values(chess::Color::Black)[1] == 1.0F);

    auto quiet = start;
    assert_incremental_update(
        accumulator, quiet,
        find_move(quiet, chess::make_square(4, 1), chess::make_square(4, 3),
                  chess::MoveFlag::Quiet));

    auto capture = position_from_fen(
        "4k3/8/8/3p4/4P3/8/8/4K3 w - - 0 1");
    assert_incremental_update(
        accumulator, capture,
        find_move(capture, chess::make_square(4, 3), chess::make_square(3, 4),
                  chess::MoveFlag::Capture));

    auto promotion = position_from_fen(
        "4k3/P7/8/8/8/8/8/4K3 w - - 0 1");
    const auto promotion_move = [&]() {
        const auto moves = chess::generate_legal_moves(promotion);
        for (std::uint16_t index = 0; index < moves.size; ++index) {
            const auto& move = moves.moves[index];
            if (move.from == chess::make_square(0, 6) &&
                move.to == chess::make_square(0, 7) &&
                move.promotion == chess::PieceType::Queen) {
                return move;
            }
        }
        assert(false);
        return chess::Move{};
    }();
    assert_incremental_update(accumulator, promotion, promotion_move);

    auto castling = position_from_fen(
        "4k2r/8/8/8/8/8/8/R3K2R w KQk - 0 1");
    assert_incremental_update(
        accumulator, castling,
        find_move(castling, chess::make_square(4, 0), chess::make_square(6, 0),
                  chess::MoveFlag::Castle));

    auto en_passant = position_from_fen(
        "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1");
    assert_incremental_update(
        accumulator, en_passant,
        find_move(en_passant, chess::make_square(4, 4),
                  chess::make_square(3, 5), chess::MoveFlag::EnPassant));

    std::filesystem::remove(weights);
}
