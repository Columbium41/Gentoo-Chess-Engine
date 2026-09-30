#include "eval/evaluator.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <optional>

#include "chess/bitboard.hpp"
#include "chess/movegen.hpp"

namespace eval {

namespace {

constexpr std::array<Score, 7> piece_values{{
    0, 100, 320, 330, 500, 900, 0,
}};

constexpr Score mobility_weight = 4;
constexpr Score doubled_pawn_penalty = 12;
constexpr Score isolated_pawn_penalty = 10;
constexpr Score passed_pawn_bonus = 14;
constexpr Score advanced_pawn_bonus = 5;
constexpr Score pawn_shield_bonus = 8;
constexpr Score king_attack_penalty = 8;
constexpr Score king_in_check_penalty = 80;
constexpr Score developed_minor_bonus = 4;
constexpr Score early_queen_penalty = 2;
constexpr Score max_early_queen_penalty = 16;

int oriented_square(chess::Color color, chess::Square square) {
    const auto value = static_cast<int>(square);
    return color == chess::Color::White ? value : 63 - value;
}

Score piece_square_bonus(chess::PieceType type, chess::Square square,
                        chess::Color color) {
    const auto oriented = static_cast<chess::Square>(
        oriented_square(color, square));
    const auto file = static_cast<int>(chess::file_of(oriented));
    const auto rank = static_cast<int>(chess::rank_of(oriented));
    const auto file_center = 3 - std::abs(2 * file - 7) / 2;
    const auto rank_center = 3 - std::abs(2 * rank - 7) / 2;
    const auto center = file_center + rank_center;

    switch (type) {
    case chess::PieceType::Pawn:
        return static_cast<Score>(rank * 3 + file_center * 2);
    case chess::PieceType::Knight:
        return static_cast<Score>(center * 4);
    case chess::PieceType::Bishop:
        return static_cast<Score>(center * 2);
    case chess::PieceType::Rook:
        return static_cast<Score>(rank * 2 +
                                  (file == 0 || file == 7 ? 0 : 2));
    case chess::PieceType::Queen:
        return 0;
    case chess::PieceType::King:
        return static_cast<Score>((rank <= 1 ? 12 : 0) - center * 2);
    case chess::PieceType::None:
        return 0;
    }
    return 0;
}

using PieceSquareTables =
    std::array<std::array<std::array<Score, 64>, 7>, 2>;

PieceSquareTables make_piece_square_tables() {
    PieceSquareTables tables{};
    for (const auto color : {chess::Color::White, chess::Color::Black}) {
        for (const auto type : {chess::PieceType::Pawn,
                                chess::PieceType::Knight,
                                chess::PieceType::Bishop,
                                chess::PieceType::Rook,
                                chess::PieceType::Queen,
                                chess::PieceType::King}) {
            for (chess::Square square = 0; square < 64U; ++square) {
                tables[chess::color_index(color)]
                      [static_cast<std::size_t>(type)][square] =
                    piece_square_bonus(type, square, color);
            }
        }
    }
    return tables;
}

const PieceSquareTables piece_square_tables = make_piece_square_tables();

struct PawnMasks {
    std::array<chess::Bitboard, 8> files{};
    std::array<chess::Bitboard, 8> adjacent_files{};
    std::array<std::array<chess::Bitboard, 8>, 2> forward_ranks{};
};

PawnMasks make_pawn_masks() {
    PawnMasks masks;
    for (chess::Square square = 0; square < 64U; ++square) {
        const auto file = chess::file_of(square);
        const auto rank = chess::rank_of(square);
        masks.files[file] |= chess::square_bit(square);
        if (file > 0U) {
            masks.adjacent_files[file] |=
                chess::square_bit(chess::make_square(file - 1U, rank));
        }
        if (file < 7U) {
            masks.adjacent_files[file] |=
                chess::square_bit(chess::make_square(file + 1U, rank));
        }
        for (std::uint8_t pawn_rank = 0; pawn_rank < 8U; ++pawn_rank) {
            if (rank > pawn_rank) {
                masks.forward_ranks[chess::color_index(chess::Color::White)]
                                   [pawn_rank] |= chess::square_bit(square);
            }
            if (rank < pawn_rank) {
                masks.forward_ranks[chess::color_index(chess::Color::Black)]
                                   [pawn_rank] |= chess::square_bit(square);
            }
        }
    }
    return masks;
}

const PawnMasks pawn_masks = make_pawn_masks();

bool is_insufficient_material_impl(const chess::Position& position) {
    const auto occupied_major =
        position.pieces(chess::Color::White, chess::PieceType::Pawn) |
        position.pieces(chess::Color::Black, chess::PieceType::Pawn) |
        position.pieces(chess::Color::White, chess::PieceType::Rook) |
        position.pieces(chess::Color::Black, chess::PieceType::Rook) |
        position.pieces(chess::Color::White, chess::PieceType::Queen) |
        position.pieces(chess::Color::Black, chess::PieceType::Queen);
    if (occupied_major != 0U) {
        return false;
    }

    const auto white_bishops =
        position.pieces(chess::Color::White, chess::PieceType::Bishop);
    const auto black_bishops =
        position.pieces(chess::Color::Black, chess::PieceType::Bishop);
    const auto minor_count = chess::popcount(
        white_bishops | black_bishops |
        position.pieces(chess::Color::White, chess::PieceType::Knight) |
        position.pieces(chess::Color::Black, chess::PieceType::Knight));
    if (minor_count <= 1) {
        return true;
    }
    if (minor_count != 2 || chess::popcount(white_bishops) != 1 ||
        chess::popcount(black_bishops) != 1) {
        return false;
    }

    const auto white_square = static_cast<chess::Square>(
        std::countr_zero(white_bishops));
    const auto black_square = static_cast<chess::Square>(
        std::countr_zero(black_bishops));
    return ((chess::file_of(white_square) + chess::rank_of(white_square)) &
            1U) ==
           ((chess::file_of(black_square) + chess::rank_of(black_square)) &
            1U);
}

std::optional<Score> terminal_score(const chess::Position& position) {
    const auto side = position.side_to_move();
    const auto moves = chess::generate_legal_moves(position);
    if (moves.size == 0) {
        return position.in_check(side) ? -kMateScore : 0;
    }
    if (position.halfmove_clock() >= chess::kFiftyMoveRuleHalfmoves) {
        return 0;
    }
    if (chess::is_threefold_repetition(position)) {
        return 0;
    }

    auto opponent_position = position.copy_without_history();
    opponent_position.set_side_to_move(chess::opposite(side));
    const auto opponent_moves =
        chess::generate_legal_moves(opponent_position);
    if (opponent_moves.size == 0 &&
        opponent_position.in_check(chess::opposite(side))) {
        return kMateScore;
    }
    return std::nullopt;
}

Score material_and_piece_square(const chess::Position& position) {
    Score score = 0;
    for (const auto color : {chess::Color::White, chess::Color::Black}) {
        const auto sign = color == chess::Color::White ? 1 : -1;
        for (const auto type : {chess::PieceType::Pawn,
                                chess::PieceType::Knight,
                                chess::PieceType::Bishop,
                                chess::PieceType::Rook,
                                chess::PieceType::Queen,
                                chess::PieceType::King}) {
            auto pieces = position.pieces(color, type);
            while (pieces != 0U) {
                const auto square = chess::pop_lsb(pieces);
                const auto value =
                    piece_values[static_cast<std::size_t>(type)] +
                    piece_square_tables[chess::color_index(color)]
                                         [static_cast<std::size_t>(type)]
                                         [square];
                score += sign * value;
            }
        }
    }
    return score;
}

Score mobility_for(const chess::Position& position, chess::Color color) {
    // Legal mobility is a calibrated evaluation feature; the fast path only
    // skips terminal detection, which search has already performed.
    if (position.side_to_move() == color) {
        return static_cast<Score>(chess::generate_legal_moves(position).size);
    }

    auto side_position = position.copy_without_history();
    side_position.set_side_to_move(color);
    return static_cast<Score>(chess::generate_legal_moves(side_position).size);
}

bool has_pawn_on_file(const chess::Position& position, chess::Color color,
                      int file) {
    if (file < 0 || file >= 8) {
        return false;
    }
    const auto pawns = position.pieces(color, chess::PieceType::Pawn);
    return (pawns & pawn_masks.files[static_cast<std::size_t>(file)]) != 0U;
}

bool is_passed_pawn(const chess::Position& position, chess::Color color,
                    chess::Square square) {
    const auto enemy = chess::opposite(color);
    const auto pawn_rank = static_cast<int>(chess::rank_of(square));
    const auto pawn_file = static_cast<int>(chess::file_of(square));
    const auto enemy_pawns = position.pieces(enemy, chess::PieceType::Pawn);
    const auto files = pawn_masks.files[static_cast<std::size_t>(pawn_file)] |
                       pawn_masks.adjacent_files[
                           static_cast<std::size_t>(pawn_file)];
    const auto forward =
        pawn_masks.forward_ranks[chess::color_index(color)]
                                [static_cast<std::size_t>(pawn_rank)];
    return (enemy_pawns & files & forward) == 0U;
}

Score pawn_structure_for(const chess::Position& position,
                         chess::Color color) {
    std::array<int, 8> file_counts{};
    Score score = 0;
    const auto pawns = position.pieces(color, chess::PieceType::Pawn);
    auto remaining = pawns;
    while (remaining != 0U) {
        const auto square = chess::pop_lsb(remaining);
        const auto file = static_cast<int>(chess::file_of(square));
        const auto rank = static_cast<int>(chess::rank_of(square));
        const auto advanced_rank =
            color == chess::Color::White ? rank : 7 - rank;
        ++file_counts[static_cast<std::size_t>(file)];
        if (!has_pawn_on_file(position, color, file - 1) &&
            !has_pawn_on_file(position, color, file + 1)) {
            score -= isolated_pawn_penalty;
        }
        if (is_passed_pawn(position, color, square)) {
            score += passed_pawn_bonus + advanced_rank * advanced_pawn_bonus;
        }
    }

    for (const auto count : file_counts) {
        if (count > 1) {
            score -= (count - 1) * doubled_pawn_penalty;
        }
    }
    return score;
}

std::optional<chess::Square> king_square(const chess::Position& position,
                                         chess::Color color) {
    const auto kings = position.pieces(color, chess::PieceType::King);
    if (kings != 0U) {
        return static_cast<chess::Square>(std::countr_zero(kings));
    }
    return std::nullopt;
}

bool is_minor_home_square(chess::Color color, chess::PieceType type,
                          chess::Square square) {
    const auto rank = static_cast<std::uint8_t>(
        color == chess::Color::White ? 0U : 7U);
    switch (type) {
    case chess::PieceType::Knight:
        return square == chess::make_square(1U, rank) ||
               square == chess::make_square(6U, rank);
    case chess::PieceType::Bishop:
        return square == chess::make_square(2U, rank) ||
               square == chess::make_square(5U, rank);
    default:
        return false;
    }
}

Score development_for(const chess::Position& position, chess::Color color) {
    Score score = 0;
    for (const auto type : {chess::PieceType::Knight,
                            chess::PieceType::Bishop}) {
        auto pieces = position.pieces(color, type);
        while (pieces != 0U) {
            const auto square = chess::pop_lsb(pieces);
            if (!is_minor_home_square(color, type, square)) {
                score += developed_minor_bonus;
            }
        }
    }
    return score;
}

Score early_queen_penalty_for(const chess::Position& position,
                              chess::Color color) {
    const auto rank = static_cast<std::uint8_t>(
        color == chess::Color::White ? 0U : 7U);
    const auto queen_home = chess::square_bit(chess::make_square(3U, rank));
    const auto queens = position.pieces(color, chess::PieceType::Queen);
    if ((queens & ~queen_home) == 0U) {
        return 0;
    }

    int undeveloped_count = 0;
    for (const auto square : {chess::make_square(1U, rank),
                              chess::make_square(2U, rank),
                              chess::make_square(5U, rank),
                              chess::make_square(6U, rank)}) {
        const auto piece = position.piece_at(square);
        if (piece == chess::make_piece(color, chess::PieceType::Knight) ||
            piece == chess::make_piece(color, chess::PieceType::Bishop)) {
            ++undeveloped_count;
        }
    }
    if (undeveloped_count < 3) {
        return 0;
    }
    return -std::min(max_early_queen_penalty,
                     static_cast<Score>(undeveloped_count) *
                         early_queen_penalty);
}

bool on_board(int file, int rank) {
    return file >= 0 && file < 8 && rank >= 0 && rank < 8;
}

Score king_safety_for(const chess::Position& position, chess::Color color) {
    const auto king = king_square(position, color);
    if (!king) {
        return 0;
    }

    const auto enemy = chess::opposite(color);
    const auto king_file = static_cast<int>(chess::file_of(*king));
    const auto king_rank = static_cast<int>(chess::rank_of(*king));
    const auto direction = color == chess::Color::White ? 1 : -1;
    Score score = chess::is_square_attacked(position, *king, enemy)
                      ? -king_in_check_penalty
                      : 0;

    for (int file = king_file - 1; file <= king_file + 1; ++file) {
        const auto shield_rank = king_rank + direction;
        if (on_board(file, shield_rank) &&
            position.piece_at(chess::make_square(
                static_cast<std::uint8_t>(file),
                static_cast<std::uint8_t>(shield_rank))) ==
                chess::make_piece(color, chess::PieceType::Pawn)) {
            score += pawn_shield_bonus;
        }
    }

    for (int file_delta = -1; file_delta <= 1; ++file_delta) {
        for (int rank_delta = -1; rank_delta <= 1; ++rank_delta) {
            if (file_delta == 0 && rank_delta == 0) {
                continue;
            }
            const auto file = king_file + file_delta;
            const auto rank = king_rank + rank_delta;
            if (on_board(file, rank) &&
                chess::is_square_attacked(
                    position,
                    chess::make_square(static_cast<std::uint8_t>(file),
                                       static_cast<std::uint8_t>(rank)),
                    enemy)) {
                score -= king_attack_penalty;
            }
        }
    }
    return score;
}

Score white_perspective_score(const chess::Position& position) {
    if (is_insufficient_material_impl(position)) {
        return 0;
    }

    Score score = material_and_piece_square(position);
    score += (mobility_for(position, chess::Color::White) -
              mobility_for(position, chess::Color::Black)) *
             mobility_weight;
    score += pawn_structure_for(position, chess::Color::White) -
             pawn_structure_for(position, chess::Color::Black);
    score += king_safety_for(position, chess::Color::White) -
             king_safety_for(position, chess::Color::Black);
    score += development_for(position, chess::Color::White) -
             development_for(position, chess::Color::Black);
    score += early_queen_penalty_for(position, chess::Color::White) -
             early_queen_penalty_for(position, chess::Color::Black);
    return std::clamp(score, -kNormalEvaluationLimit,
                      kNormalEvaluationLimit);
}

}  // namespace

bool is_insufficient_material(const chess::Position& position) {
    return is_insufficient_material_impl(position);
}

std::optional<Score> terminal_evaluation(const chess::Position& position) {
    if (const auto terminal = terminal_score(position)) {
        return terminal;
    }
    if (is_insufficient_material(position)) {
        return 0;
    }
    return std::nullopt;
}

Score evaluate_classical_fast(const chess::Position& position) {
    const auto score = white_perspective_score(position);
    return position.side_to_move() == chess::Color::White ? score : -score;
}

Score evaluate_classical(const chess::Position& position) {
    if (const auto terminal = terminal_evaluation(position)) {
        return *terminal;
    }

    return evaluate_classical_fast(position);
}

}  // namespace eval
