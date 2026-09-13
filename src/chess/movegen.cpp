#include "chess/movegen.hpp"

#include <array>
#include <cassert>
#include <cstdlib>
#include <utility>

#include "chess/bitboard.hpp"

namespace chess {

namespace {

constexpr std::array<std::pair<int, int>, 8> knight_offsets{{
    {1, 2}, {2, 1}, {2, -1}, {1, -2},
    {-1, -2}, {-2, -1}, {-2, 1}, {-1, 2},
}};

constexpr std::array<std::pair<int, int>, 8> king_offsets{{
    {1, 1}, {1, 0}, {1, -1}, {0, -1},
    {-1, -1}, {-1, 0}, {-1, 1}, {0, 1},
}};

constexpr std::array<std::pair<int, int>, 4> bishop_directions{{
    {1, 1}, {1, -1}, {-1, -1}, {-1, 1},
}};

constexpr std::array<std::pair<int, int>, 4> rook_directions{{
    {1, 0}, {0, -1}, {-1, 0}, {0, 1},
}};

bool on_board(int file, int rank) {
    return file >= 0 && file < 8 && rank >= 0 && rank < 8;
}

Square make_square(int file, int rank) {
    assert(on_board(file, rank));
    return chess::make_square(static_cast<std::uint8_t>(file),
                              static_cast<std::uint8_t>(rank));
}

void push_move(MoveList& list, Move move) {
    assert(list.size < list.moves.size());
    list.moves[list.size] = move;
    ++list.size;
}

bool legal_target(const Position& position, Square target, Color side) {
    const auto piece = position.piece_at(target);
    return piece == Piece::Empty ||
           (piece_color(piece) != side && piece_type(piece) != PieceType::King);
}

void add_promotion_moves(MoveList& list, Square from, Square to) {
    push_move(list, Move{from, to, PieceType::Queen, MoveFlag::Promotion});
    push_move(list, Move{from, to, PieceType::Rook, MoveFlag::Promotion});
    push_move(list, Move{from, to, PieceType::Bishop, MoveFlag::Promotion});
    push_move(list, Move{from, to, PieceType::Knight, MoveFlag::Promotion});
}

void add_pawn_moves(const Position& position, MoveList& list, Square from,
                    Color side) {
    const auto from_file = static_cast<int>(file_of(from));
    const auto from_rank = static_cast<int>(rank_of(from));
    const auto direction = side == Color::White ? 1 : -1;
    const auto promotion_rank = side == Color::White ? 7 : 0;
    const auto start_rank = side == Color::White ? 1 : 6;

    const auto one_rank = from_rank + direction;
    if (on_board(from_file, one_rank)) {
        const auto one_step = make_square(from_file, one_rank);
        if (position.piece_at(one_step) == Piece::Empty) {
            if (one_rank == promotion_rank) {
                add_promotion_moves(list, from, one_step);
            } else {
                push_move(list, Move{from, one_step, PieceType::None,
                                     MoveFlag::Quiet});
            }

            const auto two_rank = from_rank + 2 * direction;
            if (from_rank == start_rank && on_board(from_file, two_rank)) {
                const auto two_step = make_square(from_file, two_rank);
                if (position.piece_at(two_step) == Piece::Empty) {
                    push_move(list, Move{from, two_step, PieceType::None,
                                         MoveFlag::Quiet});
                }
            }
        }
    }

    for (const auto file_delta : {-1, 1}) {
        const auto target_file = from_file + file_delta;
        if (!on_board(target_file, one_rank)) {
            continue;
        }

        const auto target = make_square(target_file, one_rank);
        const auto target_piece = position.piece_at(target);
        if (target_piece != Piece::Empty && piece_color(target_piece) != side &&
            piece_type(target_piece) != PieceType::King) {
            if (one_rank == promotion_rank) {
                add_promotion_moves(list, from, target);
            } else {
                push_move(list, Move{from, target, PieceType::None,
                                     MoveFlag::Capture});
            }
        }

        const auto captured_rank = one_rank - direction;
        const auto captured_square = make_square(target_file, captured_rank);
        if (position.en_passant_square() == target &&
            position.piece_at(captured_square) ==
                make_piece(opposite(side), PieceType::Pawn)) {
            push_move(list, Move{from, target, PieceType::None,
                                 MoveFlag::EnPassant});
        }
    }
}

void add_leaper_moves(const Position& position, MoveList& list, Square from,
                      Color side,
                      const std::array<std::pair<int, int>, 8>& offsets) {
    const auto from_file = static_cast<int>(file_of(from));
    const auto from_rank = static_cast<int>(rank_of(from));
    for (const auto [file_delta, rank_delta] : offsets) {
        const auto target_file = from_file + file_delta;
        const auto target_rank = from_rank + rank_delta;
        if (!on_board(target_file, target_rank)) {
            continue;
        }
        const auto target = make_square(target_file, target_rank);
        if (!legal_target(position, target, side)) {
            continue;
        }
        const auto flag = position.piece_at(target) == Piece::Empty
                              ? MoveFlag::Quiet
                              : MoveFlag::Capture;
        push_move(list, Move{from, target, PieceType::None, flag});
    }
}

template <std::size_t N>
void add_sliding_moves(const Position& position, MoveList& list, Square from,
                       Color side,
                       const std::array<std::pair<int, int>, N>& directions) {
    const auto from_file = static_cast<int>(file_of(from));
    const auto from_rank = static_cast<int>(rank_of(from));
    for (const auto [file_delta, rank_delta] : directions) {
        int target_file = from_file + file_delta;
        int target_rank = from_rank + rank_delta;
        while (on_board(target_file, target_rank)) {
            const auto target = make_square(target_file, target_rank);
            const auto target_piece = position.piece_at(target);
            if (target_piece == Piece::Empty) {
                push_move(list, Move{from, target, PieceType::None,
                                     MoveFlag::Quiet});
            } else {
                if (piece_color(target_piece) != side &&
                    piece_type(target_piece) != PieceType::King) {
                    push_move(list, Move{from, target, PieceType::None,
                                         MoveFlag::Capture});
                }
                break;
            }
            target_file += file_delta;
            target_rank += rank_delta;
        }
    }
}

void add_castling_moves(const Position& position, MoveList& list, Color side) {
    if (position.in_check(side)) {
        return;
    }

    const auto enemy = opposite(side);
    const auto king_from = side == Color::White ? make_square(4, 0)
                                                 : make_square(4, 7);
    const auto king = make_piece(side, PieceType::King);
    const auto rook = make_piece(side, PieceType::Rook);
    if (position.piece_at(king_from) != king) {
        return;
    }

    const auto king_side_right = side == Color::White ? WhiteKingSide
                                                       : BlackKingSide;
    const auto queen_side_right = side == Color::White ? WhiteQueenSide
                                                        : BlackQueenSide;
    const auto king_side_rook = side == Color::White ? make_square(7, 0)
                                                      : make_square(7, 7);
    const auto queen_side_rook = side == Color::White ? make_square(0, 0)
                                                       : make_square(0, 7);
    const auto king_side_target = side == Color::White ? make_square(6, 0)
                                                        : make_square(6, 7);
    const auto queen_side_target = side == Color::White ? make_square(2, 0)
                                                         : make_square(2, 7);
    const auto king_side_cross = side == Color::White ? make_square(5, 0)
                                                       : make_square(5, 7);
    const auto queen_side_cross = side == Color::White ? make_square(3, 0)
                                                        : make_square(3, 7);
    const auto queen_side_extra = side == Color::White ? make_square(1, 0)
                                                        : make_square(1, 7);

    if ((position.castling_rights() & king_side_right) != 0U &&
        position.piece_at(king_side_rook) == rook &&
        position.piece_at(king_side_cross) == Piece::Empty &&
        position.piece_at(king_side_target) == Piece::Empty &&
        !is_square_attacked(position, king_side_cross, enemy) &&
        !is_square_attacked(position, king_side_target, enemy)) {
        push_move(list, Move{king_from, king_side_target, PieceType::None,
                             MoveFlag::Castle});
    }

    if ((position.castling_rights() & queen_side_right) != 0U &&
        position.piece_at(queen_side_rook) == rook &&
        position.piece_at(queen_side_cross) == Piece::Empty &&
        position.piece_at(queen_side_target) == Piece::Empty &&
        position.piece_at(queen_side_extra) == Piece::Empty &&
        !is_square_attacked(position, queen_side_cross, enemy) &&
        !is_square_attacked(position, queen_side_target, enemy)) {
        push_move(list, Move{king_from, queen_side_target, PieceType::None,
                             MoveFlag::Castle});
    }
}

MoveList generate_pseudo_legal_moves(const Position& position) {
    MoveList pseudo;
    const auto side = position.side_to_move();

    for (Square square = 0; square < 64U; ++square) {
        const auto piece = position.piece_at(square);
        if (piece == Piece::Empty || piece_color(piece) != side) {
            continue;
        }

        switch (piece_type(piece)) {
        case PieceType::Pawn:
            add_pawn_moves(position, pseudo, square, side);
            break;
        case PieceType::Knight:
            add_leaper_moves(position, pseudo, square, side, knight_offsets);
            break;
        case PieceType::Bishop:
            add_sliding_moves(position, pseudo, square, side, bishop_directions);
            break;
        case PieceType::Rook:
            add_sliding_moves(position, pseudo, square, side, rook_directions);
            break;
        case PieceType::Queen:
            add_sliding_moves(position, pseudo, square, side, bishop_directions);
            add_sliding_moves(position, pseudo, square, side, rook_directions);
            break;
        case PieceType::King:
            add_leaper_moves(position, pseudo, square, side, king_offsets);
            break;
        case PieceType::None:
            break;
        }
    }
    add_castling_moves(position, pseudo, side);
    return pseudo;
}

}  // namespace

bool is_square_attacked(const Position& position, Square square, Color by_color) {
    const auto target_file = static_cast<int>(file_of(square));
    const auto target_rank = static_cast<int>(rank_of(square));

    const auto pawn = make_piece(by_color, PieceType::Pawn);
    const auto pawn_direction = by_color == Color::White ? 1 : -1;
    const auto pawn_rank = target_rank - pawn_direction;
    for (const auto file_delta : {-1, 1}) {
        const auto pawn_file = target_file + file_delta;
        if (on_board(pawn_file, pawn_rank) &&
            position.piece_at(make_square(pawn_file, pawn_rank)) == pawn) {
            return true;
        }
    }

    const auto knight = make_piece(by_color, PieceType::Knight);
    for (const auto [file_delta, rank_delta] : knight_offsets) {
        const auto file = target_file + file_delta;
        const auto rank = target_rank + rank_delta;
        if (on_board(file, rank) && position.piece_at(make_square(file, rank)) ==
                                      knight) {
            return true;
        }
    }

    const auto king = make_piece(by_color, PieceType::King);
    for (const auto [file_delta, rank_delta] : king_offsets) {
        const auto file = target_file + file_delta;
        const auto rank = target_rank + rank_delta;
        if (on_board(file, rank) && position.piece_at(make_square(file, rank)) ==
                                      king) {
            return true;
        }
    }

    const auto bishop = make_piece(by_color, PieceType::Bishop);
    const auto rook = make_piece(by_color, PieceType::Rook);
    const auto queen = make_piece(by_color, PieceType::Queen);
    for (const auto [file_delta, rank_delta] : bishop_directions) {
        int file = target_file + file_delta;
        int rank = target_rank + rank_delta;
        while (on_board(file, rank)) {
            const auto piece = position.piece_at(make_square(file, rank));
            if (piece != Piece::Empty) {
                if (piece == bishop || piece == queen) {
                    return true;
                }
                break;
            }
            file += file_delta;
            rank += rank_delta;
        }
    }
    for (const auto [file_delta, rank_delta] : rook_directions) {
        int file = target_file + file_delta;
        int rank = target_rank + rank_delta;
        while (on_board(file, rank)) {
            const auto piece = position.piece_at(make_square(file, rank));
            if (piece != Piece::Empty) {
                if (piece == rook || piece == queen) {
                    return true;
                }
                break;
            }
            file += file_delta;
            rank += rank_delta;
        }
    }
    return false;
}

bool Position::in_check(Color color) const {
    const auto king = make_piece(color, PieceType::King);
    for (Square square = 0; square < 64U; ++square) {
        if (piece_at(square) == king) {
            return is_square_attacked(*this, square, opposite(color));
        }
    }
    return true;
}

MoveList generate_legal_moves(Position& position) {
    const auto pseudo = generate_pseudo_legal_moves(position);
    const auto side = position.side_to_move();

    MoveList legal;
    for (std::uint16_t index = 0; index < pseudo.size; ++index) {
        const auto move = pseudo.moves[index];
        StateInfo state;
        make_move(position, move, state);
        const auto legal_move = !position.in_check(side);
        unmake_move(position, move, state);
        if (legal_move) {
            push_move(legal, move);
        }
    }
    return legal;
}

MoveList generate_legal_moves(const Position& position) {
    auto copy = position.copy_without_history();
    return generate_legal_moves(copy);
}

}  // namespace chess
