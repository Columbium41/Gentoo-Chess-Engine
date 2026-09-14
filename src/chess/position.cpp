#include "chess/position.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdlib>
#include <limits>
#include <stdexcept>

#include "chess/bitboard.hpp"
#include "chess/fen.hpp"
#include "chess/zobrist.hpp"

namespace chess {

namespace {

std::size_t piece_type_index(PieceType type) {
    assert(type != PieceType::None);
    return static_cast<std::size_t>(type) - 1U;
}

void xor_piece_key(std::uint64_t& key, Piece piece, Square square) {
    if (piece == Piece::Empty) {
        return;
    }
    const auto color = color_index(piece_color(piece));
    const auto type = piece_type_index(piece_type(piece));
    key ^= zobrist_keys().pieces[color][type][square];
}

void xor_en_passant_key(std::uint64_t& key,
                        const std::optional<Square>& square) {
    if (square) {
        key ^= zobrist_keys().en_passant_file[file_of(*square)];
    }
}

void clear_castling_rights_for_square(std::uint8_t& rights, Square square) {
    switch (square) {
    case 0: rights = static_cast<std::uint8_t>(rights & ~WhiteQueenSide); break;
    case 7: rights = static_cast<std::uint8_t>(rights & ~WhiteKingSide); break;
    case 56: rights = static_cast<std::uint8_t>(rights & ~BlackQueenSide); break;
    case 63: rights = static_cast<std::uint8_t>(rights & ~BlackKingSide); break;
    default: break;
    }
}

void clear_castling_rights_for_piece(std::uint8_t& rights, Piece piece,
                                     Square square) {
    if (piece_type(piece) == PieceType::King) {
        if (piece_color(piece) == Color::White) {
            rights = static_cast<std::uint8_t>(rights &
                                               ~(WhiteKingSide | WhiteQueenSide));
        } else {
            rights = static_cast<std::uint8_t>(rights &
                                               ~(BlackKingSide | BlackQueenSide));
        }
    } else if (piece_type(piece) == PieceType::Rook) {
        clear_castling_rights_for_square(rights, square);
    }
}

Square rook_from_for_castle(Color color, Square king_to) {
    const auto rank = color == Color::White ? 0U : 7U;
    const auto file = file_of(king_to) == 6U ? 7U : 0U;
    return make_square(static_cast<std::uint8_t>(file),
                       static_cast<std::uint8_t>(rank));
}

Square rook_to_for_castle(Color color, Square king_to) {
    const auto rank = color == Color::White ? 0U : 7U;
    const auto file = file_of(king_to) == 6U ? 5U : 3U;
    return make_square(static_cast<std::uint8_t>(file),
                       static_cast<std::uint8_t>(rank));
}

}  // namespace

Position Position::empty() {
    Position position;
    position.board_.fill(Piece::Empty);
    return position;
}

Position Position::copy_without_history() const {
    auto copy = Position::empty();
    copy.board_ = board_;
    copy.pieces_ = pieces_;
    copy.occupancy_ = occupancy_;
    copy.side_to_move_ = side_to_move_;
    copy.castling_rights_ = castling_rights_;
    copy.en_passant_square_ = en_passant_square_;
    copy.halfmove_clock_ = halfmove_clock_;
    copy.fullmove_number_ = fullmove_number_;
    copy.key_ = key_;
    return copy;
}

Position Position::startpos() {
    constexpr auto start_fen =
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
    auto result = parse_fen(start_fen);
    if (const auto* position = std::get_if<Position>(&result)) {
        return *position;
    }
    throw std::logic_error("built-in starting FEN is invalid");
}

Color Position::side_to_move() const noexcept {
    return side_to_move_;
}

Piece Position::piece_at(Square square) const noexcept {
    assert(square < 64U);
    return board_[square];
}

Bitboard Position::pieces(Color color, PieceType type) const noexcept {
    if (type == PieceType::None) {
        return 0;
    }
    return pieces_[color_index(color)][piece_type_index(type)];
}

Bitboard Position::occupancy(Color color) const noexcept {
    return occupancy_[color_index(color)];
}

Bitboard Position::occupancy() const noexcept {
    return occupancy_[0] | occupancy_[1];
}

const std::array<Piece, 64>& Position::board() const noexcept {
    return board_;
}

std::uint8_t Position::castling_rights() const noexcept {
    return castling_rights_;
}

std::optional<Square> Position::en_passant_square() const noexcept {
    return en_passant_square_;
}

std::uint16_t Position::halfmove_clock() const noexcept {
    return halfmove_clock_;
}

std::uint16_t Position::fullmove_number() const noexcept {
    return fullmove_number_;
}

std::uint64_t Position::key() const noexcept {
    return key_;
}

const std::vector<std::uint64_t>& Position::history() const noexcept {
    return history_;
}

void Position::set_piece(Square square, Piece piece) {
    assert(square < 64U);
    clear_square(square);
    if (piece == Piece::Empty) {
        return;
    }

    board_[square] = piece;
    const auto color = piece_color(piece);
    const auto type = piece_type(piece);
    pieces_[color_index(color)][piece_type_index(type)] |= square_bit(square);
    occupancy_[color_index(color)] |= square_bit(square);
}

void Position::clear_square(Square square) {
    assert(square < 64U);
    const auto piece = board_[square];
    if (piece == Piece::Empty) {
        return;
    }

    const auto color = piece_color(piece);
    const auto type = piece_type(piece);
    board_[square] = Piece::Empty;
    pieces_[color_index(color)][piece_type_index(type)] &= ~square_bit(square);
    occupancy_[color_index(color)] &= ~square_bit(square);
}

void Position::set_side_to_move(Color color) noexcept {
    side_to_move_ = color;
}

void Position::set_castling_rights(std::uint8_t rights) noexcept {
    castling_rights_ = rights;
}

void Position::set_en_passant_square(std::optional<Square> square) noexcept {
    en_passant_square_ = square;
}

void Position::set_halfmove_clock(std::uint16_t clock) noexcept {
    halfmove_clock_ = clock;
}

void Position::set_fullmove_number(std::uint16_t number) noexcept {
    fullmove_number_ = number;
}

void Position::set_key(std::uint64_t key) noexcept {
    key_ = key;
}

void Position::rebuild_key() {
    key_ = compute_zobrist(*this);
}

void Position::reserve_history(std::size_t capacity) {
    history_.reserve(capacity);
}

void Position::initialize_history() {
    history_.clear();
    history_.reserve(256);
    repetition_start_ = 0;
    history_.push_back(key_);
}

void make_move(Position& position, Move move, StateInfo& state) {
    assert(move.from < 64U);
    assert(move.to < 64U);

    state = StateInfo{};
    state.moving_piece = position.piece_at(move.from);
    state.captured_square = move.to;
    state.castling_rights = position.castling_rights_;
    state.en_passant_square = position.en_passant_square_;
    state.halfmove_clock = position.halfmove_clock_;
    state.fullmove_number = position.fullmove_number_;
    state.side_to_move = position.side_to_move_;
    state.key = position.key_;
    state.history_size = position.history_.size();
    state.repetition_start = position.repetition_start_;

    assert(state.moving_piece != Piece::Empty);
    assert(piece_color(state.moving_piece) == position.side_to_move_);

    auto key = position.key_;
    const auto& keys = zobrist_keys();
    key ^= keys.castling[position.castling_rights_];
    xor_en_passant_key(key, position.en_passant_square_);
    xor_piece_key(key, state.moving_piece, move.from);

    position.clear_square(move.from);

    if (move.flag == MoveFlag::EnPassant) {
        const auto direction = position.side_to_move_ == Color::White ? -1 : 1;
        const auto captured_rank = static_cast<int>(rank_of(move.to)) + direction;
        state.captured_square = make_square(
            file_of(move.to), static_cast<std::uint8_t>(captured_rank));
    }
    state.captured_piece = position.piece_at(state.captured_square);
    if (move.flag == MoveFlag::EnPassant) {
        assert(state.captured_piece ==
               make_piece(opposite(position.side_to_move_), PieceType::Pawn));
    }
    if (state.captured_piece != Piece::Empty) {
        xor_piece_key(key, state.captured_piece, state.captured_square);
        position.clear_square(state.captured_square);
    }

    Piece placed_piece = state.moving_piece;
    if (move.flag == MoveFlag::Promotion) {
        assert(move.promotion != PieceType::None);
        placed_piece = make_piece(position.side_to_move_, move.promotion);
    }
    position.set_piece(move.to, placed_piece);
    xor_piece_key(key, placed_piece, move.to);

    if (move.flag == MoveFlag::Castle) {
        const auto rook_from = rook_from_for_castle(position.side_to_move_, move.to);
        const auto rook_to = rook_to_for_castle(position.side_to_move_, move.to);
        const auto rook = position.piece_at(rook_from);
        assert(piece_type(rook) == PieceType::Rook);
        xor_piece_key(key, rook, rook_from);
        position.clear_square(rook_from);
        position.set_piece(rook_to, rook);
        xor_piece_key(key, rook, rook_to);
    }

    auto rights = position.castling_rights_;
    clear_castling_rights_for_piece(rights, state.moving_piece, move.from);
    if (state.captured_piece != Piece::Empty) {
        clear_castling_rights_for_piece(rights, state.captured_piece,
                                        state.captured_square);
    }
    position.castling_rights_ = rights;

    if (piece_type(state.moving_piece) == PieceType::Pawn &&
        std::abs(static_cast<int>(rank_of(move.to)) -
                 static_cast<int>(rank_of(move.from))) == 2) {
        const auto middle_rank = static_cast<std::uint8_t>(
            (static_cast<unsigned int>(rank_of(move.to)) +
             static_cast<unsigned int>(rank_of(move.from))) /
            2U);
        position.en_passant_square_ =
            make_square(file_of(move.from), middle_rank);
    } else {
        position.en_passant_square_ = std::nullopt;
    }

    if (piece_type(state.moving_piece) == PieceType::Pawn ||
        state.captured_piece != Piece::Empty) {
        position.halfmove_clock_ = 0;
    } else if (position.halfmove_clock_ <
               std::numeric_limits<std::uint16_t>::max()) {
        ++position.halfmove_clock_;
    }
    if (position.side_to_move_ == Color::Black &&
        position.fullmove_number_ < std::numeric_limits<std::uint16_t>::max()) {
        ++position.fullmove_number_;
    }

    position.side_to_move_ = opposite(position.side_to_move_);
    key ^= keys.castling[position.castling_rights_];
    xor_en_passant_key(key, position.en_passant_square_);
    key ^= keys.side_to_move;
    position.key_ = key;
    if (!position.history_.empty()) {
        if (piece_type(state.moving_piece) == PieceType::Pawn ||
            state.captured_piece != Piece::Empty ||
            position.castling_rights_ != state.castling_rights) {
            position.repetition_start_ = position.history_.size();
        }
        position.history_.push_back(position.key_);
    }
}

void unmake_move(Position& position, Move move, const StateInfo& state) {
    assert(move.from < 64U);
    assert(move.to < 64U);

    position.clear_square(move.to);
    if (move.flag == MoveFlag::Castle) {
        const auto rook_from = rook_from_for_castle(state.side_to_move, move.to);
        const auto rook_to = rook_to_for_castle(state.side_to_move, move.to);
        const auto rook = position.piece_at(rook_to);
        position.clear_square(rook_to);
        position.set_piece(rook_from, rook);
    }
    position.set_piece(move.from, state.moving_piece);
    if (state.captured_piece != Piece::Empty) {
        position.set_piece(state.captured_square, state.captured_piece);
    }

    position.castling_rights_ = state.castling_rights;
    position.en_passant_square_ = state.en_passant_square;
    position.halfmove_clock_ = state.halfmove_clock;
    position.fullmove_number_ = state.fullmove_number;
    position.side_to_move_ = state.side_to_move;
    position.key_ = state.key;
    position.history_.resize(state.history_size);
    position.repetition_start_ = state.repetition_start;
}

bool is_threefold_repetition(const Position& position) {
    const auto& history = position.history();
    if (history.empty()) {
        return false;
    }

    const auto start = std::min(position.repetition_start_, history.size() - 1U);
    std::size_t occurrences = 0;
    for (std::size_t index = history.size() - 1U;;) {
        if (history[index] == position.key()) {
            ++occurrences;
        }
        if (index < start + 2U) {
            break;
        }
        index -= 2U;
    }
    return occurrences >= 3U;
}

}  // namespace chess
