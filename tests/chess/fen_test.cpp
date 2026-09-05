#include <cassert>
#include <optional>
#include <string>
#include <variant>

#include "chess/fen.hpp"
#include "chess/types.hpp"

int main() {
    using chess::Color;
    using chess::Piece;
    using chess::Position;

    constexpr auto start_fen =
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

    const auto start_result = chess::parse_fen(start_fen);
    assert(std::holds_alternative<Position>(start_result));
    const auto& start = std::get<Position>(start_result);
    assert(start.fen() == start_fen);
    assert(start.side_to_move() == Color::White);
    assert(start.castling_rights() == 0x0FU);
    assert(!start.en_passant_square().has_value());
    assert(start.piece_at(chess::make_square(4, 0)) == Piece::WhiteKing);
    assert(start.piece_at(chess::make_square(4, 7)) == Piece::BlackKing);

    constexpr auto en_passant_fen =
        "r3k2r/ppp2ppp/2n1b3/3Pp3/8/2N1B3/PPP2PPP/R3K2R b KQkq d3 7 12";
    const auto en_passant_result = chess::parse_fen(en_passant_fen);
    assert(std::holds_alternative<Position>(en_passant_result));
    const auto& en_passant = std::get<Position>(en_passant_result);
    assert(en_passant.side_to_move() == Color::Black);
    assert(en_passant.castling_rights() == 0x0FU);
    assert(en_passant.en_passant_square() == chess::make_square(3, 2));
    assert(en_passant.halfmove_clock() == 7U);
    assert(en_passant.fullmove_number() == 12U);
    assert(en_passant.fen() == en_passant_fen);

    constexpr const char* invalid_fens[] = {
        "8/8/8/8/8/8/8/8 w - - 0 1",
        "8/8/8/8/8/8/8/7X w - - 0 1",
        "8/8/8/8/8/8/8/7k w - - 0 1",
        "8/8/8/8/8/8/8/K6K w - - 0 1",
        "8/8/8/8/8/8/8/k6K x - - 0 1",
        "8/8/8/8/8/8/8/k6K w KQK - 0 1",
        "8/8/8/8/8/8/8/k6K w - e4 0 1",
        "8/8/8/8/8/8/8/k6K w - - -1 1",
        "8/8/8/8/8/8/8/k6K w - - 0 0",
        "8/8/8/8/8/8/8/k6K w - - 0 1 extra",
    };

    for (const auto* fen : invalid_fens) {
        assert(std::holds_alternative<chess::FenError>(chess::parse_fen(fen)));
    }
}
