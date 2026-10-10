#include "chess/movegen.hpp"

#include <array>
#include <bit>
#include <cassert>
#include <cstddef>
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

enum class RayDirection : std::size_t {
    North,
    South,
    East,
    West,
    NorthEast,
    SouthEast,
    SouthWest,
    NorthWest,
};

constexpr std::array<std::pair<int, int>, 8> ray_offsets{{
    {0, 1}, {0, -1}, {1, 0}, {-1, 0},
    {1, 1}, {1, -1}, {-1, -1}, {-1, 1},
}};

constexpr std::array<bool, 8> ray_increases_square{{
    true, false, true, false, true, false, false, true,
}};

struct AttackTables {
    std::array<std::array<Bitboard, 64>, 2> pawn_attackers{};
    std::array<Bitboard, 64> knight_attackers{};
    std::array<Bitboard, 64> king_attackers{};
    std::array<std::array<Bitboard, 8>, 64> rays{};
};

bool on_board(int file, int rank) {
    return file >= 0 && file < 8 && rank >= 0 && rank < 8;
}

Square make_square(int file, int rank) {
    assert(on_board(file, rank));
    return chess::make_square(static_cast<std::uint8_t>(file),
                              static_cast<std::uint8_t>(rank));
}

AttackTables make_attack_tables() {
    AttackTables tables;
    for (Square square = 0; square < 64U; ++square) {
        const auto target_file = static_cast<int>(file_of(square));
        const auto target_rank = static_cast<int>(rank_of(square));

        for (const auto color : {Color::White, Color::Black}) {
            const auto pawn_direction = color == Color::White ? 1 : -1;
            const auto pawn_rank = target_rank - pawn_direction;
            for (const auto file_delta : {-1, 1}) {
                const auto pawn_file = target_file + file_delta;
                if (on_board(pawn_file, pawn_rank)) {
                    tables.pawn_attackers[color_index(color)][square] |=
                        square_bit(make_square(pawn_file, pawn_rank));
                }
            }
        }

        for (const auto [file_delta, rank_delta] : knight_offsets) {
            const auto file = target_file + file_delta;
            const auto rank = target_rank + rank_delta;
            if (on_board(file, rank)) {
                tables.knight_attackers[square] |=
                    square_bit(make_square(file, rank));
            }
        }

        for (const auto [file_delta, rank_delta] : king_offsets) {
            const auto file = target_file + file_delta;
            const auto rank = target_rank + rank_delta;
            if (on_board(file, rank)) {
                tables.king_attackers[square] |=
                    square_bit(make_square(file, rank));
            }
        }

        for (std::size_t direction = 0; direction < ray_offsets.size();
             ++direction) {
            int file = target_file + ray_offsets[direction].first;
            int rank = target_rank + ray_offsets[direction].second;
            while (on_board(file, rank)) {
                tables.rays[square][direction] |=
                    square_bit(make_square(file, rank));
                file += ray_offsets[direction].first;
                rank += ray_offsets[direction].second;
            }
        }
    }
    return tables;
}

const AttackTables attack_tables = make_attack_tables();

Square nearest_blocker(Bitboard blockers, RayDirection direction) {
    assert(blockers != 0);
    const auto index = ray_increases_square[static_cast<std::size_t>(direction)]
                           ? std::countr_zero(blockers)
                           : 63 - std::countl_zero(blockers);
    return static_cast<Square>(index);
}

// Absolute pins of `side`'s pieces against its own king.
struct PinInfo {
    Bitboard pinned = 0;
    std::array<Bitboard, 64> line{};  // valid only for pinned squares
};

PinInfo compute_pins(const Position& position, Color side) {
    PinInfo info;
    const auto kings = position.pieces(side, PieceType::King);
    if (kings == 0) {
        return info;
    }
    const auto king = static_cast<Square>(std::countr_zero(kings));
    const auto enemy = opposite(side);
    const auto orthogonal = position.pieces(enemy, PieceType::Rook) |
                            position.pieces(enemy, PieceType::Queen);
    const auto diagonal = position.pieces(enemy, PieceType::Bishop) |
                          position.pieces(enemy, PieceType::Queen);
    const auto occupied = position.occupancy();
    const auto own = position.occupancy(side);
    for (std::size_t direction = 0; direction < 8U; ++direction) {
        const auto sliders = direction < 4U ? orthogonal : diagonal;
        const auto ray = attack_tables.rays[king][direction];
        if ((sliders & ray) == 0) {
            continue;
        }
        const auto ray_direction = static_cast<RayDirection>(direction);
        const auto blockers = occupied & ray;
        const auto first = nearest_blocker(blockers, ray_direction);
        if ((own & square_bit(first)) == 0) {
            continue;
        }
        const auto beyond = blockers & ~square_bit(first);
        if (beyond == 0) {
            continue;
        }
        const auto second = nearest_blocker(beyond, ray_direction);
        if ((sliders & square_bit(second)) != 0) {
            info.pinned |= square_bit(first);
            info.line[first] = ray;
        }
    }
    return info;
}

// True when a pseudo-legal move is known to be legal without make/unmake,
// assuming the side to move is not in check. False means "unknown: use the
// make/unmake test", not "illegal". King moves, castling, and en passant
// always take the slow path.
bool legal_without_make(const Position& position, const PinInfo& pins,
                        Move move) {
    if (move.flag == MoveFlag::EnPassant || move.flag == MoveFlag::Castle ||
        piece_type(position.piece_at(move.from)) == PieceType::King) {
        return false;
    }
    if ((pins.pinned & square_bit(move.from)) == 0) {
        return true;
    }
    return (pins.line[move.from] & square_bit(move.to)) != 0;
}

// Whether a piece of `type`/`color` standing on `from` attacks `target`
// given `occupied`.
bool piece_attacks(PieceType type, Color color, Square from, Square target,
                   Bitboard occupied) {
    switch (type) {
    case PieceType::Pawn:
        return (attack_tables.pawn_attackers[color_index(color)][target] &
                square_bit(from)) != 0;
    case PieceType::Knight:
        return (attack_tables.knight_attackers[target] & square_bit(from)) != 0;
    case PieceType::King:
        return (attack_tables.king_attackers[target] & square_bit(from)) != 0;
    case PieceType::None:
        return false;
    default:
        break;
    }
    for (std::size_t direction = 0; direction < 8U; ++direction) {
        const bool orthogonal = direction < 4U;
        if ((orthogonal && type == PieceType::Bishop) ||
            (!orthogonal && type == PieceType::Rook)) {
            continue;
        }
        const auto ray = attack_tables.rays[target][direction];
        if ((ray & square_bit(from)) == 0) {
            continue;
        }
        return nearest_blocker(occupied & ray,
                               static_cast<RayDirection>(direction)) == from;
    }
    return false;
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

}  // namespace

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

bool is_square_attacked(const Position& position, Square square,
                        Color by_color, Bitboard occupied,
                        Bitboard excluded_attackers) {
    assert(square < 64U);
    const auto keep = ~excluded_attackers;
    if ((attack_tables.pawn_attackers[color_index(by_color)][square] &
         position.pieces(by_color, PieceType::Pawn) & keep) != 0) {
        return true;
    }
    if ((attack_tables.knight_attackers[square] &
         position.pieces(by_color, PieceType::Knight) & keep) != 0) {
        return true;
    }
    if ((attack_tables.king_attackers[square] &
         position.pieces(by_color, PieceType::King) & keep) != 0) {
        return true;
    }
    const auto diagonal_sliders =
        (position.pieces(by_color, PieceType::Bishop) |
         position.pieces(by_color, PieceType::Queen)) & keep;
    const auto orthogonal_sliders =
        (position.pieces(by_color, PieceType::Rook) |
         position.pieces(by_color, PieceType::Queen)) & keep;
    for (std::size_t direction = 0; direction < 4U; ++direction) {
        const auto blockers = occupied & attack_tables.rays[square][direction];
        if (blockers != 0 &&
            (orthogonal_sliders &
             square_bit(nearest_blocker(
                 blockers, static_cast<RayDirection>(direction)))) != 0) {
            return true;
        }
    }
    for (std::size_t direction = 4; direction < 8U; ++direction) {
        const auto blockers = occupied & attack_tables.rays[square][direction];
        if (blockers != 0 &&
            (diagonal_sliders &
             square_bit(nearest_blocker(
                 blockers, static_cast<RayDirection>(direction)))) != 0) {
            return true;
        }
    }
    return false;
}

// The common case (current occupancy, no exclusions) keeps its own body:
// routing it through the general overload measurably slowed in_check.
bool is_square_attacked(const Position& position, Square square,
                        Color by_color) {
    assert(square < 64U);

    if ((attack_tables.pawn_attackers[color_index(by_color)][square] &
         position.pieces(by_color, PieceType::Pawn)) != 0) {
        return true;
    }
    if ((attack_tables.knight_attackers[square] &
         position.pieces(by_color, PieceType::Knight)) != 0) {
        return true;
    }
    if ((attack_tables.king_attackers[square] &
         position.pieces(by_color, PieceType::King)) != 0) {
        return true;
    }

    const auto diagonal_sliders =
        position.pieces(by_color, PieceType::Bishop) |
        position.pieces(by_color, PieceType::Queen);
    const auto orthogonal_sliders =
        position.pieces(by_color, PieceType::Rook) |
        position.pieces(by_color, PieceType::Queen);
    const auto occupied = position.occupancy();

    for (std::size_t direction = 0; direction < 4U; ++direction) {
        const auto ray_direction = static_cast<RayDirection>(direction);
        const auto blockers = occupied & attack_tables.rays[square][direction];
        if (blockers != 0 &&
            (orthogonal_sliders &
             square_bit(nearest_blocker(blockers, ray_direction))) != 0) {
            return true;
        }
    }
    for (std::size_t direction = 4; direction < 8U; ++direction) {
        const auto ray_direction = static_cast<RayDirection>(direction);
        const auto blockers = occupied & attack_tables.rays[square][direction];
        if (blockers != 0 &&
            (diagonal_sliders &
             square_bit(nearest_blocker(blockers, ray_direction))) != 0) {
            return true;
        }
    }
    return false;
}

bool gives_check(Position& position, Move move) {
    if (move.flag == MoveFlag::Castle || move.flag == MoveFlag::EnPassant ||
        move.flag == MoveFlag::Promotion) {
        // Rare special moves: use the exact make/unmake test.
        const auto enemy = opposite(position.side_to_move());
        StateInfo state;
        make_move(position, move, state);
        const bool check = position.in_check(enemy);
        unmake_move(position, move, state);
        return check;
    }
    const auto side = position.side_to_move();
    const auto enemy_kings = position.pieces(opposite(side), PieceType::King);
    if (enemy_kings == 0) {
        return true;  // matches Position::in_check for a missing king
    }
    const auto king = static_cast<Square>(std::countr_zero(enemy_kings));
    const auto occupied =
        (position.occupancy() & ~square_bit(move.from)) | square_bit(move.to);
    const auto type = piece_type(position.piece_at(move.from));
    if (piece_attacks(type, side, move.to, king, occupied)) {
        return true;  // direct check
    }
    // Discovered check: another of our pieces now sees the king. The moved
    // piece is excluded from its old square; a captured enemy piece on `to`
    // is not an attacker of its own king, so no further exclusion is needed.
    return is_square_attacked(position, king, side, occupied,
                              square_bit(move.from));
}

bool Position::in_check(Color color) const {
    const auto kings = pieces(color, PieceType::King);
    if (kings == 0) {
        return true;
    }
    const auto king_square =
        static_cast<Square>(std::countr_zero(kings));
    return is_square_attacked(*this, king_square, opposite(color));
}

MoveList generate_legal_moves(Position& position) {
    const auto pseudo = generate_pseudo_legal_moves(position);
    const auto side = position.side_to_move();
    const bool in_check = position.in_check(side);
    PinInfo pins;
    if (!in_check) {
        pins = compute_pins(position, side);
    }

    MoveList legal;
    for (std::uint16_t index = 0; index < pseudo.size; ++index) {
        const auto move = pseudo.moves[index];
        bool legal_move = !in_check && legal_without_make(position, pins, move);
        if (!legal_move) {
            StateInfo state;
            make_move(position, move, state);
            legal_move = !position.in_check(side);
            unmake_move(position, move, state);
        }
        if (legal_move) {
            push_move(legal, move);
        }
    }
    return legal;
}

MoveList generate_quiescence_moves(Position& position,
                                   bool& has_legal_moves,
                                   bool include_quiet_checks) {
    const auto side = position.side_to_move();
    if (position.in_check(side)) {
        const auto legal = generate_legal_moves(position);
        has_legal_moves = legal.size != 0U;
        return legal;
    }

    has_legal_moves = false;
    const auto pseudo = generate_pseudo_legal_moves(position);
    const auto pins = compute_pins(position, side);
    MoveList tactical;
    for (std::uint16_t index = 0; index < pseudo.size; ++index) {
        const auto move = pseudo.moves[index];
        const auto tactical_move =
            move.flag == MoveFlag::Capture ||
            move.flag == MoveFlag::EnPassant ||
            move.flag == MoveFlag::Promotion;
        bool legal = legal_without_make(position, pins, move);
        // Without quiet checks, a quiet move needs the full legality test
        // only until some legal move is known (for has_legal_moves).
        if (!legal &&
            (tactical_move || include_quiet_checks || !has_legal_moves)) {
            StateInfo state;
            make_move(position, move, state);
            legal = !position.in_check(side);
            unmake_move(position, move, state);
        }
        if (legal) {
            has_legal_moves = true;
        }
        const bool checking = include_quiet_checks && legal &&
                              !tactical_move && gives_check(position, move);
        if (legal && (tactical_move || checking)) {
            push_move(tactical, move);
        }
    }
    return tactical;
}

MoveList generate_quiescence_moves(Position& position,
                                   bool& has_legal_moves) {
    return generate_quiescence_moves(position, has_legal_moves, true);
}

MoveList generate_quiescence_moves(Position& position) {
    bool has_legal_moves = false;
    return generate_quiescence_moves(position, has_legal_moves);
}

MoveList generate_legal_moves(const Position& position) {
    auto copy = position.copy_without_history();
    return generate_legal_moves(copy);
}

}  // namespace chess
