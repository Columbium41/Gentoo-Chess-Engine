#include "chess/movegen.hpp"

#include <array>
#include <bit>
#include <cassert>
#include <cstddef>
#include <utility>

#include "chess/attacks.hpp"
#include "chess/bitboard.hpp"

namespace chess {

namespace {

// Leaper targets in the generator's fixed offset order. Move order is part
// of search behaviour (ties in move ordering), so every list below keeps the
// order of the original square-by-square generator.
struct LeaperTargets {
    std::array<std::array<Square, 8>, 64> squares{};
    std::array<std::uint8_t, 64> count{};
};

constexpr LeaperTargets make_leaper_targets(
    const std::array<std::pair<int, int>, 8>& offsets) {
    LeaperTargets targets;
    for (int square = 0; square < 64; ++square) {
        const int file = square & 7;
        const int rank = square >> 3;
        for (const auto& [file_delta, rank_delta] : offsets) {
            const int target_file = file + file_delta;
            const int target_rank = rank + rank_delta;
            if (target_file >= 0 && target_file < 8 && target_rank >= 0 &&
                target_rank < 8) {
                auto& count = targets.count[static_cast<std::size_t>(square)];
                targets.squares[static_cast<std::size_t>(square)][count] =
                    static_cast<Square>(target_rank * 8 + target_file);
                ++count;
            }
        }
    }
    return targets;
}

constexpr LeaperTargets knight_targets = make_leaper_targets({{
    {1, 2}, {2, 1}, {2, -1}, {1, -2},
    {-1, -2}, {-2, -1}, {-2, 1}, {-1, 2},
}});

constexpr LeaperTargets king_targets = make_leaper_targets({{
    {1, 1}, {1, 0}, {1, -1}, {0, -1},
    {-1, -1}, {-1, 0}, {-1, 1}, {0, 1},
}});

// Slider direction order of the original generator: bishops walk
// (1,1), (1,-1), (-1,-1), (-1,1); rooks (1,0), (0,-1), (-1,0), (0,1);
// queens the bishop directions, then the rook directions.
constexpr std::array<RayDirection, 4> bishop_directions{{
    RayDirection::NorthEast, RayDirection::SouthEast,
    RayDirection::SouthWest, RayDirection::NorthWest,
}};

constexpr std::array<RayDirection, 4> rook_directions{{
    RayDirection::East, RayDirection::South,
    RayDirection::West, RayDirection::North,
}};

constexpr bool ray_increases_square(RayDirection direction) {
    return direction == RayDirection::North ||
           direction == RayDirection::East ||
           direction == RayDirection::NorthEast ||
           direction == RayDirection::NorthWest;
}

// Which moves a generator emits. Tactical moves are captures, en passant,
// and promotions; quiet moves are the rest (including castling). Each subset
// keeps the relative order of the full list.
enum GenType : unsigned {
    kTactical = 1U,
    kQuiet = 2U,
    kAll = kTactical | kQuiet,
};

void push_move(MoveList& list, Move move) {
    assert(list.size < list.moves.size());
    list.moves[list.size] = move;
    ++list.size;
}

// Per-position constants shared by the piece generators.
struct GenerationContext {
    Color side = Color::White;
    Bitboard occupied = 0;
    Bitboard own = 0;
    Bitboard enemy = 0;
    // Squares a move may land on: empty or an enemy piece other than the king.
    Bitboard targets = 0;
    Bitboard enemy_pawns = 0;
    int en_passant = -1;
};

GenerationContext make_generation_context(const Position& position) {
    GenerationContext context;
    context.side = position.side_to_move();
    const auto enemy_color = opposite(context.side);
    context.own = position.occupancy(context.side);
    context.enemy = position.occupancy(enemy_color);
    context.occupied = context.own | context.enemy;
    context.targets =
        ~(context.own | position.pieces(enemy_color, PieceType::King));
    context.enemy_pawns = position.pieces(enemy_color, PieceType::Pawn);
    if (const auto en_passant = position.en_passant_square()) {
        context.en_passant = static_cast<int>(*en_passant);
    }
    return context;
}

void add_promotion_moves(MoveList& list, Square from, Square to) {
    push_move(list, Move{from, to, PieceType::Queen, MoveFlag::Promotion});
    push_move(list, Move{from, to, PieceType::Rook, MoveFlag::Promotion});
    push_move(list, Move{from, to, PieceType::Bishop, MoveFlag::Promotion});
    push_move(list, Move{from, to, PieceType::Knight, MoveFlag::Promotion});
}

template <unsigned Gen>
void add_pawn_moves(const GenerationContext& context, MoveList& list,
                    Square from) {
    const auto from_file = static_cast<int>(file_of(from));
    const auto from_rank = static_cast<int>(rank_of(from));
    const bool white = context.side == Color::White;
    const auto direction = white ? 1 : -1;
    const auto promotion_rank = white ? 7 : 0;
    const auto start_rank = white ? 1 : 6;

    const auto one_rank = from_rank + direction;
    if (one_rank < 0 || one_rank > 7) {
        return;
    }
    const auto one_step = make_square(static_cast<std::uint8_t>(from_file),
                                      static_cast<std::uint8_t>(one_rank));
    if ((context.occupied & square_bit(one_step)) == 0) {
        if (one_rank == promotion_rank) {
            if constexpr ((Gen & kTactical) != 0U) {
                add_promotion_moves(list, from, one_step);
            }
        } else if constexpr ((Gen & kQuiet) != 0U) {
            push_move(list, Move{from, one_step, PieceType::None,
                                 MoveFlag::Quiet});
        }

        if ((Gen & kQuiet) != 0U && from_rank == start_rank) {
            const auto two_step = make_square(
                static_cast<std::uint8_t>(from_file),
                static_cast<std::uint8_t>(from_rank + 2 * direction));
            if ((context.occupied & square_bit(two_step)) == 0) {
                push_move(list, Move{from, two_step, PieceType::None,
                                     MoveFlag::Quiet});
            }
        }
    }

    if constexpr ((Gen & kTactical) == 0U) {
        return;
    }
    for (const auto file_delta : {-1, 1}) {
        const auto target_file = from_file + file_delta;
        if (target_file < 0 || target_file > 7) {
            continue;
        }

        const auto target = make_square(static_cast<std::uint8_t>(target_file),
                                        static_cast<std::uint8_t>(one_rank));
        if ((context.enemy & context.targets & square_bit(target)) != 0) {
            if (one_rank == promotion_rank) {
                add_promotion_moves(list, from, target);
            } else {
                push_move(list, Move{from, target, PieceType::None,
                                     MoveFlag::Capture});
            }
        }

        if (context.en_passant == static_cast<int>(target)) {
            const auto captured_square =
                make_square(static_cast<std::uint8_t>(target_file),
                            static_cast<std::uint8_t>(from_rank));
            if ((context.enemy_pawns & square_bit(captured_square)) != 0) {
                push_move(list, Move{from, target, PieceType::None,
                                     MoveFlag::EnPassant});
            }
        }
    }
}

template <unsigned Gen>
Bitboard generation_targets(const GenerationContext& context) {
    if constexpr (Gen == kAll) {
        return context.targets;
    } else if constexpr (Gen == kTactical) {
        return context.targets & context.enemy;
    } else {
        return ~context.occupied;
    }
}

template <unsigned Gen>
void add_leaper_moves(const GenerationContext& context, MoveList& list,
                      Square from, const LeaperTargets& leaper) {
    const auto& squares = leaper.squares[from];
    const auto targets = generation_targets<Gen>(context);
    for (std::uint8_t index = 0; index < leaper.count[from]; ++index) {
        const auto target = squares[index];
        const auto bit = square_bit(target);
        if ((targets & bit) == 0) {
            continue;
        }
        const auto flag =
            (context.enemy & bit) != 0 ? MoveFlag::Capture : MoveFlag::Quiet;
        push_move(list, Move{from, target, PieceType::None, flag});
    }
}

// Moves along each direction in turn, nearest square first: the order of a
// ray walk that stops at the first blocker.
template <unsigned Gen>
void add_sliding_moves(const GenerationContext& context, MoveList& list,
                       Square from, Bitboard attacks,
                       const std::array<RayDirection, 4>& directions) {
    const auto targets = attacks & generation_targets<Gen>(context);
    for (const auto direction : directions) {
        auto along = targets & ray(from, direction);
        while (along != 0) {
            Square target = 0;
            if (ray_increases_square(direction)) {
                target = pop_lsb(along);
            } else {
                target = static_cast<Square>(63 - std::countl_zero(along));
                along &= ~square_bit(target);
            }
            const auto flag = (context.enemy & square_bit(target)) != 0
                                  ? MoveFlag::Capture
                                  : MoveFlag::Quiet;
            push_move(list, Move{from, target, PieceType::None, flag});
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

// Pieces of `by_color` attacking `square` given `occupied`. Leapers and
// pawns are taken from the position as is; sliders must be in `occupied`.
Bitboard attackers_to(const Position& position, Square square, Color by_color,
                      Bitboard occupied) {
    const auto diagonal = position.pieces(by_color, PieceType::Bishop) |
                          position.pieces(by_color, PieceType::Queen);
    const auto orthogonal = position.pieces(by_color, PieceType::Rook) |
                            position.pieces(by_color, PieceType::Queen);
    return (pawn_attacks(opposite(by_color), square) &
            position.pieces(by_color, PieceType::Pawn)) |
           (knight_attacks(square) &
            position.pieces(by_color, PieceType::Knight)) |
           (king_attacks(square) & position.pieces(by_color, PieceType::King)) |
           (bishop_attacks(square, occupied) & diagonal & occupied) |
           (rook_attacks(square, occupied) & orthogonal & occupied);
}

// Exact legality of pseudo-legal moves without make/unmake. A move is legal
// when the mover's king is not attacked afterwards, the same test as
// make_move + in_check.
struct LegalityInfo {
    // False when the side to move does not have exactly one king; every move
    // then takes the make/unmake test.
    bool exact = false;
    bool in_check = false;
    Square king = 0;
    Color enemy = Color::Black;
    Bitboard occupied = 0;
    // Non-king moves must land here: everything when not in check, the
    // checker or a blocking square in single check, nothing in double check.
    Bitboard check_mask = 0;
    Bitboard pinned = 0;
    // For a pinned square: the squares from the king to the pinner
    // (inclusive of the pinner). Only entries for pinned squares are set.
    std::array<Bitboard, 64> pin_line;
};

void compute_legality_info(const Position& position, LegalityInfo& info) {
    const auto side = position.side_to_move();
    const auto kings = position.pieces(side, PieceType::King);
    info.exact = std::has_single_bit(kings);
    info.pinned = 0;
    if (!info.exact) {
        info.in_check = position.in_check(side);
        return;
    }
    info.king = static_cast<Square>(std::countr_zero(kings));
    info.enemy = opposite(side);
    info.occupied = position.occupancy();

    const auto checkers =
        attackers_to(position, info.king, info.enemy, info.occupied);
    info.in_check = checkers != 0;
    if (checkers == 0) {
        info.check_mask = ~Bitboard{0};
    } else if (std::has_single_bit(checkers)) {
        const auto checker = static_cast<Square>(std::countr_zero(checkers));
        info.check_mask = checkers | between(info.king, checker);
    } else {
        info.check_mask = 0;
    }

    // Enemy sliders on an empty-board line with the king pin our piece when
    // it is the only piece between them.
    const auto own = position.occupancy(side);
    auto snipers =
        (bishop_attacks(info.king, 0) &
         (position.pieces(info.enemy, PieceType::Bishop) |
          position.pieces(info.enemy, PieceType::Queen))) |
        (rook_attacks(info.king, 0) &
         (position.pieces(info.enemy, PieceType::Rook) |
          position.pieces(info.enemy, PieceType::Queen)));
    while (snipers != 0) {
        const auto sniper = pop_lsb(snipers);
        const auto path = between(info.king, sniper);
        const auto blockers = path & info.occupied;
        if (std::has_single_bit(blockers) && (blockers & own) != 0) {
            info.pinned |= blockers;
            info.pin_line[static_cast<std::size_t>(std::countr_zero(blockers))] =
                path | square_bit(sniper);
        }
    }
}

bool legal_by_make_unmake(Position& position, Move move) {
    const auto side = position.side_to_move();
    StateInfo state;
    make_move(position, move, state);
    const bool legal = !position.in_check(side);
    unmake_move(position, move, state);
    return legal;
}

bool is_legal(Position& position, const LegalityInfo& info, Move move) {
    if (!info.exact || move.flag == MoveFlag::EnPassant) {
        return legal_by_make_unmake(position, move);
    }
    if (move.from == info.king) {
        if (move.flag == MoveFlag::Castle) {
            // The king lands on `to` and the rook jumps beside it; nothing
            // is captured.
            const auto rank = rank_of(move.to);
            const bool king_side = file_of(move.to) == 6U;
            const auto rook_from = make_square(king_side ? 7 : 0, rank);
            const auto rook_to = make_square(king_side ? 5 : 3, rank);
            const auto occupied =
                (info.occupied & ~square_bit(move.from) &
                 ~square_bit(rook_from)) |
                square_bit(move.to) | square_bit(rook_to);
            return !is_square_attacked(position, move.to, info.enemy, occupied,
                                       0);
        }
        // A piece captured on `to` never attacks its own square, so only the
        // king's old square needs removing from the occupancy.
        return !is_square_attacked(position, move.to, info.enemy,
                                   info.occupied & ~square_bit(move.from), 0);
    }
    const auto to = square_bit(move.to);
    if ((info.check_mask & to) == 0) {
        return false;
    }
    if ((info.pinned & square_bit(move.from)) != 0) {
        return (info.pin_line[move.from] & to) != 0;
    }
    return true;
}

template <unsigned Gen>
void add_piece_moves(const Position& position,
                     const GenerationContext& context, MoveList& list,
                     Square square) {
    switch (piece_type(position.piece_at(square))) {
    case PieceType::Pawn:
        add_pawn_moves<Gen>(context, list, square);
        break;
    case PieceType::Knight:
        add_leaper_moves<Gen>(context, list, square, knight_targets);
        break;
    case PieceType::Bishop:
        add_sliding_moves<Gen>(context, list, square,
                               bishop_attacks(square, context.occupied),
                               bishop_directions);
        break;
    case PieceType::Rook:
        add_sliding_moves<Gen>(context, list, square,
                               rook_attacks(square, context.occupied),
                               rook_directions);
        break;
    case PieceType::Queen:
        add_sliding_moves<Gen>(context, list, square,
                               bishop_attacks(square, context.occupied),
                               bishop_directions);
        add_sliding_moves<Gen>(context, list, square,
                               rook_attacks(square, context.occupied),
                               rook_directions);
        break;
    case PieceType::King:
        add_leaper_moves<Gen>(context, list, square, king_targets);
        break;
    case PieceType::None:
        break;
    }
}

// Pieces in square order, then castling: the original generator's order.
template <unsigned Gen>
void generate_pseudo(const Position& position, MoveList& list) {
    const auto context = make_generation_context(position);
    auto pieces = context.own;
    while (pieces != 0) {
        add_piece_moves<Gen>(position, context, list, pop_lsb(pieces));
    }
    if constexpr ((Gen & kQuiet) != 0U) {
        add_castling_moves(position, list, context.side);
    }
}

template <unsigned Gen>
MoveList generate_legal(Position& position) {
    MoveList pseudo;
    generate_pseudo<Gen>(position, pseudo);
    LegalityInfo info;
    compute_legality_info(position, info);

    MoveList legal;
    for (std::uint16_t index = 0; index < pseudo.size; ++index) {
        const auto move = pseudo.moves[index];
        if (is_legal(position, info, move)) {
            push_move(legal, move);
        }
    }
    return legal;
}

bool is_tactical(Move move) {
    return move.flag == MoveFlag::Capture ||
           move.flag == MoveFlag::EnPassant ||
           move.flag == MoveFlag::Promotion;
}

}  // namespace

MoveList generate_pseudo_legal_moves(const Position& position) {
    MoveList pseudo;
    generate_pseudo<kAll>(position, pseudo);
    return pseudo;
}

bool is_square_attacked(const Position& position, Square square,
                        Color by_color, Bitboard occupied,
                        Bitboard excluded_attackers) {
    assert(square < 64U);
    const auto keep = ~excluded_attackers;
    if ((pawn_attacks(opposite(by_color), square) &
         position.pieces(by_color, PieceType::Pawn) & keep) != 0) {
        return true;
    }
    if ((knight_attacks(square) &
         position.pieces(by_color, PieceType::Knight) & keep) != 0) {
        return true;
    }
    if ((king_attacks(square) &
         position.pieces(by_color, PieceType::King) & keep) != 0) {
        return true;
    }
    // A slider attacks only as the nearest occupied square on its ray.
    const auto queens = position.pieces(by_color, PieceType::Queen);
    const auto diagonal_sliders =
        (position.pieces(by_color, PieceType::Bishop) | queens) & keep &
        occupied;
    if (diagonal_sliders != 0 &&
        (bishop_attacks(square, occupied) & diagonal_sliders) != 0) {
        return true;
    }
    const auto orthogonal_sliders =
        (position.pieces(by_color, PieceType::Rook) | queens) & keep &
        occupied;
    return orthogonal_sliders != 0 &&
           (rook_attacks(square, occupied) & orthogonal_sliders) != 0;
}

bool is_square_attacked(const Position& position, Square square,
                        Color by_color) {
    assert(square < 64U);
    if ((pawn_attacks(opposite(by_color), square) &
         position.pieces(by_color, PieceType::Pawn)) != 0) {
        return true;
    }
    if ((knight_attacks(square) &
         position.pieces(by_color, PieceType::Knight)) != 0) {
        return true;
    }
    if ((king_attacks(square) &
         position.pieces(by_color, PieceType::King)) != 0) {
        return true;
    }
    const auto occupied = position.occupancy();
    const auto queens = position.pieces(by_color, PieceType::Queen);
    const auto diagonal_sliders =
        position.pieces(by_color, PieceType::Bishop) | queens;
    if (diagonal_sliders != 0 &&
        (bishop_attacks(square, occupied) & diagonal_sliders) != 0) {
        return true;
    }
    const auto orthogonal_sliders =
        position.pieces(by_color, PieceType::Rook) | queens;
    return orthogonal_sliders != 0 &&
           (rook_attacks(square, occupied) & orthogonal_sliders) != 0;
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
    const auto king_bit = Bitboard{1} << std::countr_zero(enemy_kings);
    const auto king = static_cast<Square>(std::countr_zero(enemy_kings));
    const auto occupied =
        (position.occupancy() & ~square_bit(move.from)) | square_bit(move.to);
    Bitboard direct = 0;
    switch (piece_type(position.piece_at(move.from))) {
    case PieceType::Pawn: direct = pawn_attacks(side, move.to); break;
    case PieceType::Knight: direct = knight_attacks(move.to); break;
    case PieceType::Bishop: direct = bishop_attacks(move.to, occupied); break;
    case PieceType::Rook: direct = rook_attacks(move.to, occupied); break;
    case PieceType::Queen: direct = queen_attacks(move.to, occupied); break;
    case PieceType::King: direct = king_attacks(move.to); break;
    case PieceType::None: break;
    }
    if ((direct & king_bit) != 0) {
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
    return generate_legal<kAll>(position);
}

MoveList generate_legal_tactical_moves(Position& position) {
    return generate_legal<kTactical>(position);
}

MoveList generate_legal_quiet_moves(Position& position) {
    return generate_legal<kQuiet>(position);
}

bool is_legal_move(Position& position, Move move) {
    if (move.from >= 64U || move.to >= 64U) {
        return false;
    }
    const auto piece = position.piece_at(move.from);
    if (piece == Piece::Empty ||
        piece_color(piece) != position.side_to_move()) {
        return false;
    }
    // Generate this one piece's moves (castling for a castle), then apply
    // the usual legality test to the match.
    MoveList pseudo;
    const auto context = make_generation_context(position);
    if (move.flag == MoveFlag::Castle) {
        add_castling_moves(position, pseudo, context.side);
    } else {
        add_piece_moves<kAll>(position, context, pseudo, move.from);
    }
    for (std::uint16_t index = 0; index < pseudo.size; ++index) {
        const auto candidate = pseudo.moves[index];
        if (candidate.from == move.from && candidate.to == move.to &&
            candidate.promotion == move.promotion &&
            candidate.flag == move.flag) {
            LegalityInfo info;
            compute_legality_info(position, info);
            return is_legal(position, info, move);
        }
    }
    return false;
}

MoveList generate_quiescence_moves(Position& position,
                                   bool& has_legal_moves,
                                   bool include_quiet_checks) {
    LegalityInfo info;
    compute_legality_info(position, info);
    if (info.in_check) {
        const auto legal = generate_legal_moves(position);
        has_legal_moves = legal.size != 0U;
        return legal;
    }

    if (!include_quiet_checks) {
        // Legal tactical moves in full-list order. Quiet moves are generated
        // only to find one legal move when there is no tactical one.
        MoveList pseudo;
        generate_pseudo<kTactical>(position, pseudo);
        MoveList tactical;
        for (std::uint16_t index = 0; index < pseudo.size; ++index) {
            if (is_legal(position, info, pseudo.moves[index])) {
                push_move(tactical, pseudo.moves[index]);
            }
        }
        has_legal_moves = tactical.size != 0U;
        if (!has_legal_moves) {
            MoveList quiet;
            generate_pseudo<kQuiet>(position, quiet);
            for (std::uint16_t index = 0; index < quiet.size; ++index) {
                if (is_legal(position, info, quiet.moves[index])) {
                    has_legal_moves = true;
                    break;
                }
            }
        }
        return tactical;
    }

    has_legal_moves = false;
    const auto pseudo = generate_pseudo_legal_moves(position);
    MoveList tactical;
    for (std::uint16_t index = 0; index < pseudo.size; ++index) {
        const auto move = pseudo.moves[index];
        if (!is_legal(position, info, move)) {
            continue;
        }
        has_legal_moves = true;
        if (is_tactical(move) || gives_check(position, move)) {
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
