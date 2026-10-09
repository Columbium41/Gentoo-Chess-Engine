#include <cassert>
#include <variant>

#include "chess/fen.hpp"
#include "search/move_ordering.hpp"

namespace {
chess::Position at(const char* fen) {
    auto parsed = chess::parse_fen(fen);
    assert(std::holds_alternative<chess::Position>(parsed));
    return std::get<chess::Position>(parsed);
}
chess::Move capture(int from_file, int from_rank, int to_file, int to_rank) {
    return chess::Move{chess::make_square(from_file, from_rank),
                       chess::make_square(to_file, to_rank),
                       chess::PieceType::None, chess::MoveFlag::Capture};
}
}  // namespace

int main() {
    // Undefended pawn: RxP wins a pawn.
    assert(search::see(at("4k3/8/8/4p3/8/8/8/K3R3 w - - 0 1"),
                       capture(4, 0, 4, 4)) == 100);
    // Pawn defended by pawn: QxP loses the queen for a pawn.
    assert(search::see(at("4k3/8/5p2/4p3/8/8/8/K3Q3 w - - 0 1"),
                       capture(4, 0, 4, 4)) == 100 - 900);
    // Doubled rooks (x-ray) against a single defender: R takes pawn,
    // R recaptures, R recaptures: +100 - 500 + 500 = +100.
    assert(search::see(at("4r1k1/8/8/4p3/8/8/4R3/K3R3 w - - 0 1"),
                       capture(4, 1, 4, 4)) == 100);
    // Knight takes a pawn defended by a pawn: 100 - 320.
    assert(search::see(at("4k3/8/3p4/4p3/8/5N2/8/K7 w - - 0 1"),
                       capture(5, 2, 4, 4)) == 100 - 320);
    // A king may not recapture onto a defended square: RxP defended only by
    // the king, with a second rook behind, wins the pawn (+100).
    assert(search::see(at("8/8/8/3kp3/8/8/4R3/K3R3 w - - 0 1"),
                       capture(4, 1, 4, 4)) == 100);
    return 0;
}
