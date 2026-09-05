#include <cassert>
#include <cstdint>
#include <string>
#include <variant>

#include "chess/fen.hpp"
#include "chess/move.hpp"
#include "chess/movegen.hpp"

namespace {

std::uint64_t perft(chess::Position& position, int depth) {
    if (depth == 0) {
        return 1;
    }

    const auto moves = chess::generate_legal_moves(position);
    if (depth == 1) {
        return moves.size;
    }

    std::uint64_t nodes = 0;
    for (std::uint16_t index = 0; index < moves.size; ++index) {
        chess::StateInfo state;
        chess::make_move(position, moves.moves[index], state);
        nodes += perft(position, depth - 1);
        chess::unmake_move(position, moves.moves[index], state);
    }
    return nodes;
}

void assert_perft(const char* fen, int depth, std::uint64_t expected) {
    const auto result = chess::parse_fen(fen);
    assert(std::holds_alternative<chess::Position>(result));
    auto position = std::get<chess::Position>(result);
    assert(perft(position, depth) == expected);
}

bool has_move(const chess::MoveList& moves, chess::Square from, chess::Square to,
              chess::MoveFlag flag) {
    for (std::uint16_t index = 0; index < moves.size; ++index) {
        const auto& move = moves.moves[index];
        if (move.from == from && move.to == to && move.flag == flag) {
            return true;
        }
    }
    return false;
}

}  // namespace

int main() {
    constexpr auto start_fen =
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
    assert_perft(start_fen, 1, 20);
    assert_perft(start_fen, 2, 400);
    assert_perft(start_fen, 3, 8902);
    assert_perft(start_fen, 4, 197281);

    constexpr auto kiwipete =
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1";
    assert_perft(kiwipete, 1, 48);
    assert_perft(kiwipete, 2, 2039);
    assert_perft(kiwipete, 3, 97862);

    constexpr auto position_three =
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1";
    assert_perft(position_three, 1, 14);
    assert_perft(position_three, 2, 191);
    assert_perft(position_three, 3, 2812);

    constexpr auto position_four =
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1";
    assert_perft(position_four, 1, 6);
    assert_perft(position_four, 2, 264);
    assert_perft(position_four, 3, 9467);

    constexpr auto position_five =
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8";
    assert_perft(position_five, 1, 44);
    assert_perft(position_five, 2, 1486);
    assert_perft(position_five, 3, 62379);

    constexpr auto position_six =
        "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10";
    assert_perft(position_six, 1, 46);
    assert_perft(position_six, 2, 2079);
    assert_perft(position_six, 3, 89890);

    constexpr auto promotion = "8/P6k/8/8/8/8/6K1/8 w - - 0 1";
    assert_perft(promotion, 1, 12);
    const auto promotion_result = chess::parse_fen(promotion);
    assert(std::holds_alternative<chess::Position>(promotion_result));
    const auto promotion_moves =
        chess::generate_legal_moves(std::get<chess::Position>(promotion_result));
    assert(has_move(promotion_moves, chess::make_square(0, 6),
                    chess::make_square(0, 7), chess::MoveFlag::Promotion));

    constexpr auto en_passant = "8/8/8/3pP3/8/8/8/4K2k w - d6 0 1";
    const auto en_passant_result = chess::parse_fen(en_passant);
    assert(std::holds_alternative<chess::Position>(en_passant_result));
    const auto en_passant_moves =
        chess::generate_legal_moves(std::get<chess::Position>(en_passant_result));
    assert(has_move(en_passant_moves, chess::make_square(4, 4),
                    chess::make_square(3, 5), chess::MoveFlag::EnPassant));
}
