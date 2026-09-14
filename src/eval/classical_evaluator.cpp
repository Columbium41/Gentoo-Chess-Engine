#include "eval/evaluator.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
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
        return static_cast<Score>(center * 2);
    case chess::PieceType::King:
        return static_cast<Score>((rank <= 1 ? 12 : 0) - center * 2);
    case chess::PieceType::None:
        return 0;
    }
    return 0;
}

bool is_insufficient_material(const chess::Position& position) {
    int minor_count = 0;
    std::array<int, 2> bishop_counts{};
    bool bishops_only = true;
    int bishop_color = -1;

    for (chess::Square square = 0; square < 64U; ++square) {
        const auto piece = position.piece_at(square);
        if (piece == chess::Piece::Empty) {
            continue;
        }

        const auto type = chess::piece_type(piece);
        if (type == chess::PieceType::Pawn ||
            type == chess::PieceType::Rook ||
            type == chess::PieceType::Queen) {
            return false;
        }
        if (type == chess::PieceType::Knight) {
            ++minor_count;
            bishops_only = false;
        } else if (type == chess::PieceType::Bishop) {
            ++minor_count;
            ++bishop_counts[chess::color_index(chess::piece_color(piece))];
            const auto current_color =
                (static_cast<int>(chess::file_of(square)) +
                 static_cast<int>(chess::rank_of(square))) &
                1;
            if (bishop_color == -1) {
                bishop_color = current_color;
            } else if (bishop_color != current_color) {
                bishops_only = false;
            }
        }
    }

    return minor_count <= 1 ||
           (minor_count == 2 && bishops_only && bishop_color != -1 &&
            bishop_counts[0] == 1 && bishop_counts[1] == 1);
}

std::optional<Score> terminal_score(const chess::Position& position) {
    const auto side = position.side_to_move();
    const auto moves = chess::generate_legal_moves(position);
    if (moves.size == 0) {
        return position.in_check(side) ? -kMateScore : 0;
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
    for (chess::Square square = 0; square < 64U; ++square) {
        const auto piece = position.piece_at(square);
        if (piece == chess::Piece::Empty) {
            continue;
        }

        const auto type = chess::piece_type(piece);
        const auto value = piece_values[static_cast<std::size_t>(type)] +
                           piece_square_bonus(type, square,
                                              chess::piece_color(piece));
        score += chess::piece_color(piece) == chess::Color::White ? value
                                                                   : -value;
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
    for (chess::Square square = 0; square < 64U; ++square) {
        if ((pawns & chess::square_bit(square)) != 0 &&
            static_cast<int>(chess::file_of(square)) == file) {
            return true;
        }
    }
    return false;
}

bool is_passed_pawn(const chess::Position& position, chess::Color color,
                    chess::Square square) {
    const auto enemy = chess::opposite(color);
    const auto pawn_rank = static_cast<int>(chess::rank_of(square));
    const auto pawn_file = static_cast<int>(chess::file_of(square));
    const auto direction = color == chess::Color::White ? 1 : -1;
    const auto enemy_pawns = position.pieces(enemy, chess::PieceType::Pawn);

    for (chess::Square enemy_square = 0; enemy_square < 64U;
         ++enemy_square) {
        if ((enemy_pawns & chess::square_bit(enemy_square)) == 0) {
            continue;
        }
        const auto enemy_file = static_cast<int>(chess::file_of(enemy_square));
        const auto enemy_rank = static_cast<int>(chess::rank_of(enemy_square));
        if (std::abs(enemy_file - pawn_file) <= 1 &&
            (enemy_rank - pawn_rank) * direction > 0) {
            return false;
        }
    }
    return true;
}

Score pawn_structure_for(const chess::Position& position,
                         chess::Color color) {
    std::array<int, 8> file_counts{};
    Score score = 0;
    const auto pawns = position.pieces(color, chess::PieceType::Pawn);

    for (chess::Square square = 0; square < 64U; ++square) {
        if ((pawns & chess::square_bit(square)) == 0) {
            continue;
        }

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
    const auto king = chess::make_piece(color, chess::PieceType::King);
    for (chess::Square square = 0; square < 64U; ++square) {
        if (position.piece_at(square) == king) {
            return square;
        }
    }
    return std::nullopt;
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
    if (is_insufficient_material(position)) {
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
    return std::clamp(score, -kNormalEvaluationLimit,
                      kNormalEvaluationLimit);
}

}  // namespace

Score evaluate_classical_fast(const chess::Position& position) {
    const auto score = white_perspective_score(position);
    return position.side_to_move() == chess::Color::White ? score : -score;
}

Score evaluate_classical(const chess::Position& position) {
    if (const auto terminal = terminal_score(position)) {
        return *terminal;
    }

    return evaluate_classical_fast(position);
}

}  // namespace eval
