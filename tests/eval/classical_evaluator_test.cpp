#include <cassert>
#include <cstdlib>
#include <variant>

#include "chess/fen.hpp"
#include "eval/evaluator.hpp"

namespace {

chess::Position position_from_fen(const char* fen) {
    const auto result = chess::parse_fen(fen);
    assert(std::holds_alternative<chess::Position>(result));
    return std::get<chess::Position>(result);
}

}  // namespace

int main() {
    const auto start = chess::Position::startpos();
    assert(eval::evaluate_classical(start) == 0);

    const auto white_to_move = position_from_fen(
        "4k3/8/8/8/8/8/8/4KQ2 w - - 0 1");
    auto black_to_move = white_to_move;
    black_to_move.set_side_to_move(chess::Color::Black);
    assert(eval::evaluate_classical(white_to_move) > 0);
    assert(eval::evaluate_classical(white_to_move) ==
           -eval::evaluate_classical(black_to_move));

    const auto checkmate = position_from_fen(
        "7k/6Q1/6K1/8/8/8/8/8 b - - 0 1");
    assert(eval::evaluate_classical(checkmate) <= -eval::kMateScore);

    const auto stalemate = position_from_fen(
        "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1");
    assert(eval::evaluate_classical(stalemate) == 0);

    const auto kings_only = position_from_fen(
        "4k3/8/8/8/8/8/8/4K3 w - - 0 1");
    const auto bishop_only = position_from_fen(
        "4k3/8/8/8/8/8/2B5/4K3 w - - 0 1");
    const auto two_bishops = position_from_fen(
        "4k3/8/8/8/4B3/8/2B5/4K3 w - - 0 1");
    assert(eval::evaluate_classical(kings_only) == 0);
    assert(eval::evaluate_classical(bishop_only) == 0);
    assert(eval::evaluate_classical(two_bishops) > 0);

    const auto original = position_from_fen(
        "4k3/8/3p4/4P3/2N5/8/8/4K3 w - - 7 12");
    const auto mirrored = position_from_fen(
        "3k4/8/5n2/8/3p4/4P3/8/3K4 b - - 7 12");
    assert(eval::evaluate_classical(original) ==
           eval::evaluate_classical(mirrored));

    const auto advanced_original = position_from_fen(
        "4k3/8/8/4P3/8/8/8/4K3 w - - 0 1");
    const auto advanced_mirrored = position_from_fen(
        "3k4/8/8/8/3p4/8/8/3K4 b - - 0 1");
    assert(eval::evaluate_classical(advanced_original) ==
           eval::evaluate_classical(advanced_mirrored));

    const auto pinned_rook = position_from_fen(
        "4r1k1/8/8/8/8/8/4R3/4K3 w - - 0 1");
    assert(eval::evaluate_classical_fast(pinned_rook) ==
           eval::evaluate_classical(pinned_rook));
    assert(std::abs(eval::evaluate_classical_fast(checkmate)) <
           eval::kMateScore);
    assert(std::abs(eval::evaluate_classical_fast(stalemate)) <
           eval::kMateScore);

    assert(std::abs(eval::evaluate_classical(white_to_move)) < eval::kMateScore);
}
