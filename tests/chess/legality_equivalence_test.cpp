#include <cassert>
#include <cstdint>
#include <random>
#include <variant>

#include "chess/fen.hpp"
#include "chess/movegen.hpp"

namespace {

bool same(const chess::Move& a, const chess::Move& b) {
    return a.from == b.from && a.to == b.to && a.promotion == b.promotion &&
           a.flag == b.flag;
}

// Reference legality: make every pseudo-legal move and test the mover's king.
chess::MoveList reference_legal(chess::Position& position) {
    const auto pseudo = chess::generate_pseudo_legal_moves(position);
    const auto side = position.side_to_move();
    chess::MoveList legal;
    for (std::uint16_t i = 0; i < pseudo.size; ++i) {
        chess::StateInfo state;
        chess::make_move(position, pseudo.moves[i], state);
        const bool ok = !position.in_check(side);
        chess::unmake_move(position, pseudo.moves[i], state);
        if (ok) {
            legal.moves[legal.size++] = pseudo.moves[i];
        }
    }
    return legal;
}

// Reference quiescence list: legal captures, en passant, promotions, and
// quiet checking moves when not in check; every legal move when in check.
chess::MoveList reference_quiescence(chess::Position& position,
                                     const chess::MoveList& legal) {
    const auto side = position.side_to_move();
    if (position.in_check(side)) {
        return legal;
    }
    chess::MoveList tactical;
    for (std::uint16_t i = 0; i < legal.size; ++i) {
        const auto move = legal.moves[i];
        const bool tactical_move = move.flag == chess::MoveFlag::Capture ||
                                   move.flag == chess::MoveFlag::EnPassant ||
                                   move.flag == chess::MoveFlag::Promotion;
        chess::StateInfo state;
        chess::make_move(position, move, state);
        const bool checking = position.in_check(chess::opposite(side));
        chess::unmake_move(position, move, state);
        if (tactical_move || checking) {
            tactical.moves[tactical.size++] = move;
        }
    }
    return tactical;
}

void assert_same_list(const chess::MoveList& lhs, const chess::MoveList& rhs) {
    assert(lhs.size == rhs.size);
    for (std::uint16_t i = 0; i < lhs.size; ++i) {
        assert(same(lhs.moves[i], rhs.moves[i]));
    }
}

void check_position(chess::Position& position) {
    const auto fast = chess::generate_legal_moves(position);
    const auto slow = reference_legal(position);
    assert_same_list(fast, slow);

    const auto side = position.side_to_move();
    for (std::uint16_t i = 0; i < slow.size; ++i) {
        const auto move = slow.moves[i];
        chess::StateInfo state;
        chess::make_move(position, move, state);
        const bool expected = position.in_check(chess::opposite(side));
        chess::unmake_move(position, move, state);
        assert(chess::gives_check(position, move) == expected);
    }

    bool has_legal_moves = false;
    const auto quiescence =
        chess::generate_quiescence_moves(position, has_legal_moves);
    assert(has_legal_moves == (slow.size != 0U));
    assert_same_list(quiescence, reference_quiescence(position, slow));

    // Without quiet checks: the reference list filtered to tactical moves
    // (every legal move when in check), with the same has_legal_moves.
    bool has_legal_without_checks = !has_legal_moves;
    const auto without_checks = chess::generate_quiescence_moves(
        position, has_legal_without_checks, false);
    assert(has_legal_without_checks == has_legal_moves);
    const auto reference = reference_quiescence(position, slow);
    if (position.in_check(side)) {
        assert_same_list(without_checks, reference);
    } else {
        chess::MoveList tactical_only;
        for (std::uint16_t i = 0; i < reference.size; ++i) {
            const auto move = reference.moves[i];
            if (move.flag == chess::MoveFlag::Capture ||
                move.flag == chess::MoveFlag::EnPassant ||
                move.flag == chess::MoveFlag::Promotion) {
                tactical_only.moves[tactical_only.size++] = move;
            }
        }
        assert_same_list(without_checks, tactical_only);
    }
}

}  // namespace

int main() {
    const char* roots[] = {
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        "8/8/8/2k5/3Pp3/8/8/4K2R b K d3 0 1",  // en passant pin/discovery cases
        "8/8/8/K2Pp2r/8/8/8/7k w - e6 0 1",     // horizontal en passant pin
        "4k3/8/8/8/1b6/8/3P4/4K3 w - - 0 1",    // pinned pawn
    };
    std::mt19937 rng(12345);
    int checked = 0;
    for (const auto* fen : roots) {
        for (int game = 0; game < 50; ++game) {
            auto parsed = chess::parse_fen(fen);
            assert(std::holds_alternative<chess::Position>(parsed));
            auto position = std::get<chess::Position>(parsed);
            for (int ply = 0; ply < 80; ++ply) {
                check_position(position);
                ++checked;
                const auto moves = chess::generate_legal_moves(position);
                if (moves.size == 0) {
                    break;
                }
                chess::StateInfo state;
                chess::make_move(position, moves.moves[rng() % moves.size],
                                 state);
            }
        }
    }
    assert(checked > 10'000);
    return 0;
}
