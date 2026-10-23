// Table-driven attacks and move generation against the original
// square-by-square ray walk: identical attack sets, attack tests, and
// pseudo-legal move lists in identical order (move order affects search).
#include <array>
#include <cassert>
#include <cstdint>
#include <random>
#include <utility>
#include <variant>

#include "chess/attacks.hpp"
#include "chess/fen.hpp"
#include "chess/movegen.hpp"

namespace {

using chess::Bitboard;
using chess::Color;
using chess::Move;
using chess::MoveFlag;
using chess::Piece;
using chess::PieceType;
using chess::Position;
using chess::Square;

using Offsets8 = std::array<std::pair<int, int>, 8>;
using Offsets4 = std::array<std::pair<int, int>, 4>;

constexpr Offsets8 knight_offsets{{
    {1, 2}, {2, 1}, {2, -1}, {1, -2},
    {-1, -2}, {-2, -1}, {-2, 1}, {-1, 2},
}};
constexpr Offsets8 king_offsets{{
    {1, 1}, {1, 0}, {1, -1}, {0, -1},
    {-1, -1}, {-1, 0}, {-1, 1}, {0, 1},
}};
constexpr Offsets4 bishop_directions{{
    {1, 1}, {1, -1}, {-1, -1}, {-1, 1},
}};
constexpr Offsets4 rook_directions{{
    {1, 0}, {0, -1}, {-1, 0}, {0, 1},
}};

bool on_board(int file, int rank) {
    return file >= 0 && file < 8 && rank >= 0 && rank < 8;
}

Square at(int file, int rank) {
    return chess::make_square(static_cast<std::uint8_t>(file),
                              static_cast<std::uint8_t>(rank));
}

Bitboard walk(Square square, Bitboard occupied, const Offsets4& directions) {
    Bitboard attacks = 0;
    for (const auto [df, dr] : directions) {
        int file = chess::file_of(square) + df;
        int rank = chess::rank_of(square) + dr;
        while (on_board(file, rank)) {
            attacks |= chess::square_bit(at(file, rank));
            if ((occupied & chess::square_bit(at(file, rank))) != 0) {
                break;
            }
            file += df;
            rank += dr;
        }
    }
    return attacks;
}

Bitboard leaper(Square square, const Offsets8& offsets) {
    Bitboard attacks = 0;
    for (const auto [df, dr] : offsets) {
        const int file = chess::file_of(square) + df;
        const int rank = chess::rank_of(square) + dr;
        if (on_board(file, rank)) {
            attacks |= chess::square_bit(at(file, rank));
        }
    }
    return attacks;
}

// Reference attack test: the attacker must be on its own square, sliders
// must be the nearest piece of `occupied` along their ray.
bool reference_attacked(const Position& position, Square square, Color by,
                        Bitboard occupied, Bitboard excluded) {
    for (Square from = 0; from < 64U; ++from) {
        const auto piece = position.piece_at(from);
        if (piece == Piece::Empty || chess::piece_color(piece) != by ||
            (excluded & chess::square_bit(from)) != 0) {
            continue;
        }
        const auto target = chess::square_bit(square);
        switch (chess::piece_type(piece)) {
        case PieceType::Pawn: {
            const int rank = chess::rank_of(from) + (by == Color::White ? 1 : -1);
            for (const int df : {-1, 1}) {
                const int file = chess::file_of(from) + df;
                if (on_board(file, rank) &&
                    (chess::square_bit(at(file, rank)) & target) != 0) {
                    return true;
                }
            }
            break;
        }
        case PieceType::Knight:
            if ((leaper(from, knight_offsets) & target) != 0) return true;
            break;
        case PieceType::King:
            if ((leaper(from, king_offsets) & target) != 0) return true;
            break;
        case PieceType::Bishop:
        case PieceType::Rook:
        case PieceType::Queen: {
            if ((occupied & chess::square_bit(from)) == 0) {
                break;
            }
            const auto type = chess::piece_type(piece);
            if (type != PieceType::Rook &&
                (walk(from, occupied, bishop_directions) & target) != 0) {
                return true;
            }
            if (type != PieceType::Bishop &&
                (walk(from, occupied, rook_directions) & target) != 0) {
                return true;
            }
            break;
        }
        case PieceType::None:
            break;
        }
    }
    return false;
}

bool legal_target(const Position& position, Square target, Color side) {
    const auto piece = position.piece_at(target);
    return piece == Piece::Empty || (chess::piece_color(piece) != side &&
                                     chess::piece_type(piece) != PieceType::King);
}

void push(chess::MoveList& list, Move move) {
    list.moves[list.size++] = move;
}

void add_promotions(chess::MoveList& list, Square from, Square to) {
    for (const auto type : {PieceType::Queen, PieceType::Rook,
                            PieceType::Bishop, PieceType::Knight}) {
        push(list, Move{from, to, type, MoveFlag::Promotion});
    }
}

// The original generator: squares in index order, rays walked outward.
chess::MoveList reference_pseudo_legal(const Position& position) {
    chess::MoveList list;
    const auto side = position.side_to_move();
    const auto enemy = chess::opposite(side);
    for (Square from = 0; from < 64U; ++from) {
        const auto piece = position.piece_at(from);
        if (piece == Piece::Empty || chess::piece_color(piece) != side) {
            continue;
        }
        const int file = chess::file_of(from);
        const int rank = chess::rank_of(from);
        const auto type = chess::piece_type(piece);
        if (type == PieceType::Pawn) {
            const int dir = side == Color::White ? 1 : -1;
            const int promo = side == Color::White ? 7 : 0;
            const int start = side == Color::White ? 1 : 6;
            const int one = rank + dir;
            if (!on_board(file, one)) {
                continue;
            }
            if (position.piece_at(at(file, one)) == Piece::Empty) {
                if (one == promo) {
                    add_promotions(list, from, at(file, one));
                } else {
                    push(list, Move{from, at(file, one), PieceType::None,
                                    MoveFlag::Quiet});
                }
                if (rank == start &&
                    position.piece_at(at(file, rank + 2 * dir)) == Piece::Empty) {
                    push(list, Move{from, at(file, rank + 2 * dir),
                                    PieceType::None, MoveFlag::Quiet});
                }
            }
            for (const int df : {-1, 1}) {
                if (!on_board(file + df, one)) {
                    continue;
                }
                const auto target = at(file + df, one);
                const auto victim = position.piece_at(target);
                if (victim != Piece::Empty && chess::piece_color(victim) != side &&
                    chess::piece_type(victim) != PieceType::King) {
                    if (one == promo) {
                        add_promotions(list, from, target);
                    } else {
                        push(list, Move{from, target, PieceType::None,
                                        MoveFlag::Capture});
                    }
                }
                if (position.en_passant_square() == target &&
                    position.piece_at(at(file + df, rank)) ==
                        chess::make_piece(enemy, PieceType::Pawn)) {
                    push(list, Move{from, target, PieceType::None,
                                    MoveFlag::EnPassant});
                }
            }
            continue;
        }
        if (type == PieceType::Knight || type == PieceType::King) {
            for (const auto [df, dr] :
                 type == PieceType::Knight ? knight_offsets : king_offsets) {
                if (!on_board(file + df, rank + dr)) {
                    continue;
                }
                const auto target = at(file + df, rank + dr);
                if (!legal_target(position, target, side)) {
                    continue;
                }
                push(list, Move{from, target, PieceType::None,
                                position.piece_at(target) == Piece::Empty
                                    ? MoveFlag::Quiet
                                    : MoveFlag::Capture});
            }
            continue;
        }
        const auto slide = [&](const Offsets4& directions) {
            for (const auto [df, dr] : directions) {
                int f = file + df;
                int r = rank + dr;
                while (on_board(f, r)) {
                    const auto target = at(f, r);
                    const auto victim = position.piece_at(target);
                    if (victim == Piece::Empty) {
                        push(list, Move{from, target, PieceType::None,
                                        MoveFlag::Quiet});
                    } else {
                        if (chess::piece_color(victim) != side &&
                            chess::piece_type(victim) != PieceType::King) {
                            push(list, Move{from, target, PieceType::None,
                                            MoveFlag::Capture});
                        }
                        break;
                    }
                    f += df;
                    r += dr;
                }
            }
        };
        if (type != PieceType::Rook) slide(bishop_directions);
        if (type != PieceType::Bishop) slide(rook_directions);
    }
    // Castling: identical rules, appended last.
    if (!position.in_check(side)) {
        const int rank = side == Color::White ? 0 : 7;
        const auto king = chess::make_piece(side, PieceType::King);
        const auto rook = chess::make_piece(side, PieceType::Rook);
        const auto empty = [&](int f) {
            return position.piece_at(at(f, rank)) == Piece::Empty;
        };
        const auto safe = [&](int f) {
            return !reference_attacked(position, at(f, rank), enemy,
                                       position.occupancy(), 0);
        };
        const auto rights = position.castling_rights();
        const auto king_side = side == Color::White ? chess::WhiteKingSide
                                                    : chess::BlackKingSide;
        const auto queen_side = side == Color::White ? chess::WhiteQueenSide
                                                     : chess::BlackQueenSide;
        if (position.piece_at(at(4, rank)) == king) {
            if ((rights & king_side) != 0 &&
                position.piece_at(at(7, rank)) == rook && empty(5) &&
                empty(6) && safe(5) && safe(6)) {
                push(list, Move{at(4, rank), at(6, rank), PieceType::None,
                                MoveFlag::Castle});
            }
            if ((rights & queen_side) != 0 &&
                position.piece_at(at(0, rank)) == rook && empty(3) &&
                empty(2) && empty(1) && safe(3) && safe(2)) {
                push(list, Move{at(4, rank), at(2, rank), PieceType::None,
                                MoveFlag::Castle});
            }
        }
    }
    return list;
}

bool same(const Move& a, const Move& b) {
    return a.from == b.from && a.to == b.to && a.promotion == b.promotion &&
           a.flag == b.flag;
}

void assert_same_list(const chess::MoveList& lhs, const chess::MoveList& rhs) {
    assert(lhs.size == rhs.size);
    for (std::uint16_t i = 0; i < lhs.size; ++i) {
        assert(same(lhs.moves[i], rhs.moves[i]));
    }
}

void check_tables(std::mt19937_64& rng) {
    for (Square square = 0; square < 64U; ++square) {
        assert(chess::knight_attacks(square) == leaper(square, knight_offsets));
        assert(chess::king_attacks(square) == leaper(square, king_offsets));
        for (int trial = 0; trial < 200; ++trial) {
            // Sparse and dense occupancies.
            const auto occupied = trial % 2 == 0 ? rng() & rng() : rng() | rng();
            assert(chess::bishop_attacks(square, occupied) ==
                   walk(square, occupied, bishop_directions));
            assert(chess::rook_attacks(square, occupied) ==
                   walk(square, occupied, rook_directions));
        }
        for (Square other = 0; other < 64U; ++other) {
            const int df = chess::file_of(other) - chess::file_of(square);
            const int dr = chess::rank_of(other) - chess::rank_of(square);
            const bool aligned = square != other &&
                                 (df == 0 || dr == 0 || df == dr || df == -dr);
            Bitboard expected = 0;
            if (aligned) {
                const int step_file = (df > 0) - (df < 0);
                const int step_rank = (dr > 0) - (dr < 0);
                int file = chess::file_of(square) + step_file;
                int rank = chess::rank_of(square) + step_rank;
                while (at(file, rank) != other) {
                    expected |= chess::square_bit(at(file, rank));
                    file += step_file;
                    rank += step_rank;
                }
            }
            assert(chess::between(square, other) == expected);
        }
    }
}

bool contains(const chess::MoveList& list, const Move& move) {
    for (std::uint16_t i = 0; i < list.size; ++i) {
        if (same(list.moves[i], move)) {
            return true;
        }
    }
    return false;
}

// The split generators partition the legal list in its order, and
// is_legal_move is exactly membership in it.
void check_split_generation(Position& position, std::mt19937_64& rng) {
    const auto legal = chess::generate_legal_moves(position);
    chess::MoveList tactical;
    chess::MoveList quiet;
    for (std::uint16_t i = 0; i < legal.size; ++i) {
        const auto move = legal.moves[i];
        const bool is_tactical = move.flag == MoveFlag::Capture ||
                                 move.flag == MoveFlag::EnPassant ||
                                 move.flag == MoveFlag::Promotion;
        push(is_tactical ? tactical : quiet, move);
        assert(chess::is_legal_move(position, move));
    }
    assert_same_list(chess::generate_legal_tactical_moves(position), tactical);
    assert_same_list(chess::generate_legal_quiet_moves(position), quiet);

    const auto pseudo = chess::generate_pseudo_legal_moves(position);
    for (std::uint16_t i = 0; i < pseudo.size; ++i) {
        assert(chess::is_legal_move(position, pseudo.moves[i]) ==
               contains(legal, pseudo.moves[i]));
    }
    // Arbitrary moves, as a stale or colliding TT entry might hold.
    constexpr std::array<MoveFlag, 5> flags{
        MoveFlag::Quiet, MoveFlag::Capture, MoveFlag::EnPassant,
        MoveFlag::Castle, MoveFlag::Promotion};
    constexpr std::array<PieceType, 3> promotions{
        PieceType::None, PieceType::Queen, PieceType::Knight};
    for (int trial = 0; trial < 64; ++trial) {
        const Move move{static_cast<Square>(rng() % 64U),
                        static_cast<Square>(rng() % 64U),
                        promotions[rng() % promotions.size()],
                        flags[rng() % flags.size()]};
        assert(chess::is_legal_move(position, move) == contains(legal, move));
    }
}

void check_position(Position& position, std::mt19937_64& rng) {
    assert_same_list(chess::generate_pseudo_legal_moves(position),
                     reference_pseudo_legal(position));
    check_split_generation(position, rng);

    for (Square square = 0; square < 64U; ++square) {
        for (const auto color : {Color::White, Color::Black}) {
            const bool expected = reference_attacked(
                position, square, color, position.occupancy(), 0);
            assert(chess::is_square_attacked(position, square, color) ==
                   expected);
            assert(chess::is_square_attacked(position, square, color,
                                             position.occupancy(), 0) ==
                   expected);
            // Arbitrary occupancy and exclusions (as SEE uses them).
            const auto occupied = position.occupancy() & (rng() | rng());
            const auto excluded = rng() & rng();
            assert(chess::is_square_attacked(position, square, color, occupied,
                                             excluded) ==
                   reference_attacked(position, square, color, occupied,
                                      excluded));
        }
    }
}

}  // namespace

int main() {
    std::mt19937_64 rng(20261022);
    check_tables(rng);

    const char* roots[] = {
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        "8/8/8/2k5/3Pp3/8/8/4K2R b K d3 0 1",
        "8/8/8/K2Pp2r/8/8/8/7k w - e6 0 1",
        "4k3/8/8/8/1b6/8/3P4/4K3 w - - 0 1",
    };
    int checked = 0;
    for (const auto* fen : roots) {
        for (int game = 0; game < 12; ++game) {
            auto parsed = chess::parse_fen(fen);
            assert(std::holds_alternative<Position>(parsed));
            auto position = std::get<Position>(parsed);
            for (int ply = 0; ply < 80; ++ply) {
                check_position(position, rng);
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
    assert(checked > 2'000);
    return 0;
}
