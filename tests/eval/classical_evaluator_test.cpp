#include <cassert>
#include <cstdlib>
#include <variant>

#include "chess/fen.hpp"
#include "chess/movegen.hpp"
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

    const auto fifty_move = position_from_fen(
        "4k3/8/8/8/8/8/8/R3K3 w - - 100 1");
    assert(chess::generate_legal_moves(fifty_move).size != 0U);
    assert(eval::evaluate_classical(fifty_move) == 0);

    const auto original = position_from_fen(
        "4k3/8/3p4/4P3/2N5/8/8/4K3 w - - 7 12");
    const auto mirrored = position_from_fen(
        "3k4/8/8/5n2/3p4/4P3/8/3K4 b - - 7 12");
    assert(eval::evaluate_classical(original) ==
           eval::evaluate_classical(mirrored));

    const auto advanced_original = position_from_fen(
        "4k3/8/8/4P3/8/8/8/4K3 w - - 0 1");
    const auto advanced_mirrored = position_from_fen(
        "3k4/8/8/8/3p4/8/8/3K4 b - - 0 1");
    assert(eval::evaluate_classical(advanced_original) ==
           eval::evaluate_classical(advanced_mirrored));

    const auto knight_on_home_square = position_from_fen(
        "4k3/p7/8/8/5P2/8/P4P2/4K1N1 w - - 0 1");
    const auto developed_knight = position_from_fen(
        "4k3/p7/8/8/5P2/7N/P4P2/4K3 w - - 0 1");
    assert(eval::evaluate_classical(developed_knight) >
           eval::evaluate_classical(knight_on_home_square));

    const auto symmetric_early_queens = position_from_fen(
        "rnb1kbnr/pppppppp/8/7Q/q7/8/PPPPPPPP/RNB1KBNR w - - 0 1");
    const auto symmetric_early_queens_mirror = position_from_fen(
        "rnbk1bnr/pppppppp/8/7Q/q7/8/PPPPPPPP/RNBK1BNR b - - 0 1");
    assert(eval::evaluate_classical(symmetric_early_queens) ==
           eval::evaluate_classical(symmetric_early_queens_mirror));

    const auto queen_b2 = position_from_fen(
        "k7/8/8/8/8/8/1Q6/7K w - - 0 1");
    const auto queen_b3 = position_from_fen(
        "k7/8/8/8/8/1Q6/8/7K w - - 0 1");
    // b2 and b3 have equal legal mobility and no king-ring interaction in
    // this fixture; equality therefore guards the zero queen PST branch.
    assert(eval::evaluate_classical(queen_b2) ==
           eval::evaluate_classical(queen_b3));

    const auto queen_home_isolated = position_from_fen(
        "k7/8/8/8/8/8/8/1NBQ1BNK w - - 0 1");
    const auto queen_early_isolated = position_from_fen(
        "k7/8/8/8/8/8/8/1NB1QBNK w - - 0 1");
    const auto home_score = eval::evaluate_classical(queen_home_isolated);
    const auto early_score = eval::evaluate_classical(queen_early_isolated);
    assert(home_score > early_score);
    // Four occupied home squares is the maximum representable count. The
    // tuned 2 cp term remains below the defensive 16 cp cap.
    assert(home_score - early_score == 8);
    const auto queen_home_two_symmetric = position_from_fen(
        "k7/8/8/8/8/N6N/8/2BQ1B1K w - - 0 1");
    const auto queen_early_two_symmetric = position_from_fen(
        "k7/8/8/8/8/N6N/8/2B1QB1K w - - 0 1");
    // With exactly two original minor-piece home squares occupied, moving
    // the queen off d1 does not trigger the early-queen penalty.
    assert(eval::evaluate_classical(queen_home_two_symmetric) ==
           eval::evaluate_classical(queen_early_two_symmetric));

    const auto queen_home_three_isolated = position_from_fen(
        "k7/8/8/8/8/7N/8/1NBQ1B1K w - - 0 1");
    const auto queen_early_three_isolated = position_from_fen(
        "k7/8/8/8/8/7N/8/1NB1QB1K w - - 0 1");
    const auto three_home_score =
        eval::evaluate_classical(queen_home_three_isolated);
    const auto three_early_score =
        eval::evaluate_classical(queen_early_three_isolated);
    // The isolated pair has equal non-queen terms; the calibrated 2 cp term
    // therefore charges 3 * 2 cp at the threshold.
    assert(three_home_score - three_early_score == 6);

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
