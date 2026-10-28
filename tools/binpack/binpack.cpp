#include "binpack.hpp"

#include <bit>
#include <optional>

#include "chess/attacks.hpp"
#include "chess/bitboard.hpp"
#include "chess/zobrist.hpp"

namespace binpack {

namespace {

using chess::Bitboard;
using chess::Color;
using chess::Move;
using chess::MoveFlag;
using chess::MoveList;
using chess::Piece;
using chess::PieceType;
using chess::Position;
using chess::Square;

constexpr Square square_at(std::uint8_t file, std::uint8_t rank) noexcept {
    return chess::make_square(file, rank);
}

Square nth_set_square(Bitboard bits, std::uint32_t n) {
    for (std::uint32_t index = 0; index < n && bits != 0; ++index) {
        bits &= bits - 1U;
    }
    if (bits == 0) {
        throw DecodeError("move index out of range");
    }
    return static_cast<Square>(std::countr_zero(bits));
}

// Finds the legal move matching a decoded (from, to, promotion). Castling
// arrives as "king takes own rook" and is mapped to the king's target.
Move match_legal(const MoveList& legal, Square from,
                 Square to, PieceType promotion, bool castle) {
    if (castle) {
        if (chess::rank_of(from) != chess::rank_of(to)) {
            throw DecodeError("invalid castling move");
        }
        const auto file = chess::file_of(to) > chess::file_of(from) ? 6U : 2U;
        to = square_at(static_cast<std::uint8_t>(file), chess::rank_of(from));
    }
    for (std::uint16_t index = 0; index < legal.size; ++index) {
        const auto& move = legal.moves[index];
        if (move.from == from && move.to == to && move.promotion == promotion &&
            (move.flag == MoveFlag::Castle) == castle) {
            return move;
        }
    }
    throw DecodeError("decoded move is not legal");
}

}  // namespace

namespace detail {
std::uint16_t read_be16(const std::uint8_t* data) noexcept {
    return static_cast<std::uint16_t>((static_cast<unsigned>(data[0]) << 8U) |
                                      data[1]);
}
}  // namespace detail

std::uint16_t signed_to_unsigned(std::int16_t value) noexcept {
    auto bits = static_cast<std::uint16_t>(value);
    if ((bits & 0x8000U) != 0U) {
        bits = static_cast<std::uint16_t>(bits ^ 0x7FFFU);
    }
    return static_cast<std::uint16_t>((bits << 1U) | (bits >> 15U));
}

std::int16_t unsigned_to_signed(std::uint16_t value) noexcept {
    auto bits = static_cast<std::uint16_t>((value << 15U) | (value >> 1U));
    if ((bits & 0x8000U) != 0U) {
        bits = static_cast<std::uint16_t>(bits ^ 0x7FFFU);
    }
    return static_cast<std::int16_t>(bits);
}

unsigned index_bits(std::uint64_t count) noexcept {
    return count <= 1U ? 0U : static_cast<unsigned>(std::bit_width(count - 1U));
}

std::uint32_t BitReader::read(unsigned count) {
    if (count == 0U) {
        return 0;
    }
    if (count > 16U || bit_ + count > size_ * 8U) {
        throw DecodeError("movetext ends inside a move");
    }
    std::uint32_t value = 0;
    for (unsigned index = 0; index < count; ++index) {
        const auto byte = data_[bit_ >> 3U];
        const auto shift = 7U - static_cast<unsigned>(bit_ & 7U);
        value = (value << 1U) | ((static_cast<unsigned>(byte) >> shift) & 1U);
        ++bit_;
    }
    return value;
}

std::uint16_t BitReader::read_vle(unsigned block_bits) {
    const auto mask = (1U << block_bits) - 1U;
    std::uint32_t value = 0;
    for (unsigned shift = 0;; shift += block_bits) {
        if (shift >= 16U) {
            throw DecodeError("variable-length score is too long");
        }
        const auto block = read(block_bits + 1U);
        value |= (block & mask) << shift;
        if ((block >> block_bits) == 0U) {
            break;
        }
    }
    return static_cast<std::uint16_t>(value);
}

Position decode_position(const std::uint8_t* data, std::uint16_t ply,
                         std::uint16_t rule50) {
    Bitboard occupied = 0;
    for (std::size_t index = 0; index < 8; ++index) {
        occupied = (occupied << 8U) | data[index];
    }
    if (std::popcount(occupied) > 32) {
        throw DecodeError("more than 32 pieces");
    }
    auto position = Position::empty();
    auto side = Color::White;
    std::uint8_t castling = 0;
    std::optional<Square> en_passant;
    int white_kings = 0;
    int black_kings = 0;
    int nibble_index = 0;
    for (Bitboard bits = occupied; bits != 0; bits &= bits - 1U, ++nibble_index) {
        const auto square = static_cast<Square>(std::countr_zero(bits));
        const auto byte = data[8 + nibble_index / 2];
        const auto nibble =
            (nibble_index % 2 == 0) ? (byte & 0x0FU) : (byte >> 4U);
        Piece piece = Piece::Empty;
        if (nibble < 12U) {
            // Reference order: pawn, knight, bishop, rook, queen, king, each
            // white then black.
            const auto type = static_cast<PieceType>(nibble / 2U + 1U);
            const auto color = (nibble % 2U) == 0U ? Color::White : Color::Black;
            piece = chess::make_piece(color, type);
        } else if (nibble == 12U) {
            // Pawn that just made a double push: the en-passant square is
            // behind it.
            const auto rank = chess::rank_of(square);
            if (en_passant || (rank != 3U && rank != 4U)) {
                throw DecodeError("invalid en-passant marker");
            }
            const bool white = rank == 3U;
            piece = white ? Piece::WhitePawn : Piece::BlackPawn;
            en_passant = static_cast<Square>(white ? square - 8U : square + 8U);
        } else if (nibble == 13U || nibble == 14U) {
            const bool white = nibble == 13U;
            const auto rank = white ? 0U : 7U;
            const auto file = chess::file_of(square);
            if (chess::rank_of(square) != rank || (file != 0U && file != 7U)) {
                throw DecodeError("castling rook on a non-corner square");
            }
            piece = white ? Piece::WhiteRook : Piece::BlackRook;
            castling |= white ? (file == 7U ? chess::WhiteKingSide
                                            : chess::WhiteQueenSide)
                              : (file == 7U ? chess::BlackKingSide
                                            : chess::BlackQueenSide);
        } else {
            piece = Piece::BlackKing;
            side = Color::Black;
        }
        if (piece == Piece::WhiteKing) ++white_kings;
        if (piece == Piece::BlackKing) ++black_kings;
        if (chess::piece_type(piece) == PieceType::Pawn &&
            (chess::rank_of(square) == 0U || chess::rank_of(square) == 7U)) {
            throw DecodeError("pawn on the first or last rank");
        }
        position.set_piece(square, piece);
    }
    if (white_kings != 1 || black_kings != 1) {
        throw DecodeError("position needs exactly one king per side");
    }
    if ((castling & (chess::WhiteKingSide | chess::WhiteQueenSide)) != 0U &&
        position.piece_at(square_at(4, 0)) != Piece::WhiteKing) {
        throw DecodeError("white castling rights without a king on e1");
    }
    if ((castling & (chess::BlackKingSide | chess::BlackQueenSide)) != 0U &&
        position.piece_at(square_at(4, 7)) != Piece::BlackKing) {
        throw DecodeError("black castling rights without a king on e8");
    }
    if (en_passant) {
        // The pawn behind the square moved last, so the other side moves.
        const bool white_pawn = chess::rank_of(*en_passant) == 2U;
        if ((side == Color::Black) != white_pawn) {
            throw DecodeError("en-passant marker contradicts side to move");
        }
    }
    position.set_side_to_move(side);
    position.set_castling_rights(castling);
    position.set_en_passant_square(en_passant);
    position.set_halfmove_clock(rule50);
    position.set_fullmove_number(static_cast<std::uint16_t>(ply / 2U + 1U));
    if (position.in_check(chess::opposite(side))) {
        throw DecodeError("side not to move is in check");
    }
    position.rebuild_key();
    return position;
}

bool normalize_en_passant(Position& position, const MoveList& legal) {
    if (!position.en_passant_square()) {
        return false;
    }
    for (std::uint16_t index = 0; index < legal.size; ++index) {
        if (legal.moves[index].flag == MoveFlag::EnPassant) {
            return false;
        }
    }
    const auto file = chess::file_of(*position.en_passant_square());
    position.set_en_passant_square(std::nullopt);
    position.set_key(position.key() ^ chess::zobrist_keys().en_passant_file[file]);
    return true;
}

Move decode_stem_move(std::uint16_t packed,
                      const MoveList& legal) {
    if (packed == 0U) {
        throw DecodeError("null stem move");
    }
    const auto type = packed >> 14U;
    const auto from = static_cast<Square>((packed >> 8U) & 63U);
    const auto to = static_cast<Square>((packed >> 2U) & 63U);
    auto promotion = PieceType::None;
    if (type == 1U) {
        promotion = static_cast<PieceType>(
            static_cast<unsigned>(PieceType::Knight) + (packed & 3U));
    }
    return match_legal(legal, from, to, promotion, type == 2U);
}

Move decode_movetext_move(const Position& position, BitReader& reader,
                          const MoveList& legal) {
    const auto side = position.side_to_move();
    const auto ours = position.occupancy(side);
    const auto theirs = position.occupancy(chess::opposite(side));
    const auto occupied = ours | theirs;

    const auto piece_index = reader.read(
        index_bits(static_cast<std::uint64_t>(std::popcount(ours))));
    const auto from = nth_set_square(ours, piece_index);
    const auto type = chess::piece_type(position.piece_at(from));

    switch (type) {
    case PieceType::Pawn: {
        const bool white = side == Color::White;
        Bitboard targets = theirs;
        if (const auto ep = position.en_passant_square()) {
            targets |= chess::square_bit(*ep);
        }
        Bitboard destinations = chess::pawn_attacks(side, from) & targets;
        const auto forward = static_cast<Square>(white ? from + 8U : from - 8U);
        if ((occupied & chess::square_bit(forward)) == 0U) {
            destinations |= chess::square_bit(forward);
            const auto start_rank = white ? 1U : 6U;
            const auto double_push =
                static_cast<Square>(white ? from + 16U : from - 16U);
            if (chess::rank_of(from) == start_rank &&
                (occupied & chess::square_bit(double_push)) == 0U) {
                destinations |= chess::square_bit(double_push);
            }
        }
        const auto count = static_cast<std::uint64_t>(std::popcount(destinations));
        const auto promotion_rank = white ? 6U : 1U;
        if (chess::rank_of(from) == promotion_rank) {
            const auto index = reader.read(index_bits(count * 4U));
            const auto promotion = static_cast<PieceType>(
                static_cast<unsigned>(PieceType::Knight) + index % 4U);
            return match_legal(legal, from,
                               nth_set_square(destinations, index / 4U),
                               promotion, false);
        }
        const auto index = reader.read(index_bits(count));
        return match_legal(legal, from,
                           nth_set_square(destinations, index), PieceType::None,
                           false);
    }
    case PieceType::King: {
        const auto attacks = chess::king_attacks(from) & ~ours;
        const auto attack_count =
            static_cast<std::uint32_t>(std::popcount(attacks));
        const auto rights = position.castling_rights();
        const std::uint8_t long_right =
            side == Color::White ? chess::WhiteQueenSide : chess::BlackQueenSide;
        const std::uint8_t short_right =
            side == Color::White ? chess::WhiteKingSide : chess::BlackKingSide;
        const auto castlings = static_cast<std::uint32_t>(
            ((rights & long_right) != 0U ? 1U : 0U) +
            ((rights & short_right) != 0U ? 1U : 0U));
        const auto index = reader.read(index_bits(attack_count + castlings));
        if (index >= attack_count) {
            const bool long_castle =
                index == attack_count && (rights & long_right) != 0U;
            const auto rank = chess::rank_of(from);
            const auto rook = square_at(long_castle ? 0U : 7U, rank);
            return match_legal(legal, from, rook, PieceType::None, true);
        }
        return match_legal(legal, from, nth_set_square(attacks, index),
                           PieceType::None, false);
    }
    case PieceType::Knight:
    case PieceType::Bishop:
    case PieceType::Rook:
    case PieceType::Queen: {
        Bitboard attacks = 0;
        if (type == PieceType::Knight) {
            attacks = chess::knight_attacks(from);
        } else if (type == PieceType::Bishop) {
            attacks = chess::bishop_attacks(from, occupied);
        } else if (type == PieceType::Rook) {
            attacks = chess::rook_attacks(from, occupied);
        } else {
            attacks = chess::queen_attacks(from, occupied);
        }
        attacks &= ~ours;
        const auto index = reader.read(
            index_bits(static_cast<std::uint64_t>(std::popcount(attacks))));
        return match_legal(legal, from, nth_set_square(attacks, index),
                           PieceType::None, false);
    }
    case PieceType::None:
        break;
    }
    throw DecodeError("piece index points at an empty square");
}

bool is_capture(const Position& position, Move move) noexcept {
    return move.flag == MoveFlag::Capture || move.flag == MoveFlag::EnPassant ||
           (move.flag == MoveFlag::Promotion &&
            position.piece_at(move.to) != Piece::Empty);
}

std::string move_to_uci(Move move) {
    std::string text;
    text += static_cast<char>('a' + chess::file_of(move.from));
    text += static_cast<char>('1' + chess::rank_of(move.from));
    text += static_cast<char>('a' + chess::file_of(move.to));
    text += static_cast<char>('1' + chess::rank_of(move.to));
    switch (move.promotion) {
    case PieceType::Knight: text += 'n'; break;
    case PieceType::Bishop: text += 'b'; break;
    case PieceType::Rook: text += 'r'; break;
    case PieceType::Queen: text += 'q'; break;
    default: break;
    }
    return text;
}

}  // namespace binpack
