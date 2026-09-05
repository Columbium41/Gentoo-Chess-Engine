#include "chess/fen.hpp"

#include <charconv>
#include <cctype>
#include <limits>
#include <sstream>
#include <utility>

namespace chess {

namespace {

std::variant<Position, FenError> error(std::string message) {
    return FenError{std::move(message)};
}

Piece piece_from_char(char symbol) {
    switch (symbol) {
    case 'P': return Piece::WhitePawn;
    case 'N': return Piece::WhiteKnight;
    case 'B': return Piece::WhiteBishop;
    case 'R': return Piece::WhiteRook;
    case 'Q': return Piece::WhiteQueen;
    case 'K': return Piece::WhiteKing;
    case 'p': return Piece::BlackPawn;
    case 'n': return Piece::BlackKnight;
    case 'b': return Piece::BlackBishop;
    case 'r': return Piece::BlackRook;
    case 'q': return Piece::BlackQueen;
    case 'k': return Piece::BlackKing;
    default: return Piece::Empty;
    }
}

char piece_to_char(Piece piece) {
    switch (piece) {
    case Piece::WhitePawn: return 'P';
    case Piece::WhiteKnight: return 'N';
    case Piece::WhiteBishop: return 'B';
    case Piece::WhiteRook: return 'R';
    case Piece::WhiteQueen: return 'Q';
    case Piece::WhiteKing: return 'K';
    case Piece::BlackPawn: return 'p';
    case Piece::BlackKnight: return 'n';
    case Piece::BlackBishop: return 'b';
    case Piece::BlackRook: return 'r';
    case Piece::BlackQueen: return 'q';
    case Piece::BlackKing: return 'k';
    case Piece::Empty: return '1';
    }
    return '1';
}

template <typename Integer>
std::optional<Integer> parse_integer(std::string_view text) {
    if (text.empty()) {
        return std::nullopt;
    }

    Integer value{};
    const auto* first = text.data();
    const auto* last = first + text.size();
    const auto result = std::from_chars(first, last, value);
    if (result.ec != std::errc{} || result.ptr != last) {
        return std::nullopt;
    }
    return value;
}

std::optional<Square> parse_square(std::string_view text) {
    if (text.size() != 2U || text[0] < 'a' || text[0] > 'h' ||
        text[1] < '1' || text[1] > '8') {
        return std::nullopt;
    }
    return make_square(static_cast<std::uint8_t>(text[0] - 'a'),
                       static_cast<std::uint8_t>(text[1] - '1'));
}

}  // namespace

std::variant<Position, FenError> parse_fen(std::string_view fen) {
    std::istringstream input{std::string(fen)};
    std::string board_field;
    std::string active_color;
    std::string castling;
    std::string en_passant;
    std::string halfmove;
    std::string fullmove;
    std::string extra;

    if (!(input >> board_field >> active_color >> castling >> en_passant >>
          halfmove >> fullmove) || (input >> extra)) {
        return error("FEN must contain exactly six fields");
    }

    Position position = Position::empty();
    int rank = 7;
    int file = 0;
    int white_kings = 0;
    int black_kings = 0;

    for (const char symbol : board_field) {
        if (symbol == '/') {
            if (file != 8 || rank == 0) {
                return error("invalid FEN board ranks");
            }
            --rank;
            file = 0;
            continue;
        }

        if (file >= 8) {
            return error("FEN board rank contains too many squares");
        }

        if (std::isdigit(static_cast<unsigned char>(symbol)) != 0) {
            const auto empty_squares = static_cast<int>(symbol - '0');
            if (empty_squares < 1 || empty_squares > 8 ||
                file + empty_squares > 8) {
                return error("invalid FEN empty-square count");
            }
            file += empty_squares;
            continue;
        }

        const auto piece = piece_from_char(symbol);
        if (piece == Piece::Empty) {
            return error("invalid FEN piece symbol");
        }

        const auto square = make_square(static_cast<std::uint8_t>(file),
                                        static_cast<std::uint8_t>(rank));
        const auto type = piece_type(piece);
        if (type == PieceType::Pawn && (rank == 0 || rank == 7)) {
            return error("pawn on first or eighth rank");
        }
        if (piece == Piece::WhiteKing) {
            ++white_kings;
        } else if (piece == Piece::BlackKing) {
            ++black_kings;
        }
        position.set_piece(square, piece);
        ++file;
    }

    if (rank != 0 || file != 8) {
        return error("FEN board must contain eight complete ranks");
    }
    if (white_kings != 1 || black_kings != 1) {
        return error("FEN must contain exactly one king per side");
    }

    if (active_color == "w") {
        position.set_side_to_move(Color::White);
    } else if (active_color == "b") {
        position.set_side_to_move(Color::Black);
    } else {
        return error("invalid FEN active color");
    }

    std::uint8_t rights = 0;
    if (castling != "-") {
        for (const char right : castling) {
            std::uint8_t value = 0;
            switch (right) {
            case 'K': value = WhiteKingSide; break;
            case 'Q': value = WhiteQueenSide; break;
            case 'k': value = BlackKingSide; break;
            case 'q': value = BlackQueenSide; break;
            default: return error("invalid FEN castling rights");
            }
            if ((rights & value) != 0U) {
                return error("duplicate FEN castling right");
            }
            rights = static_cast<std::uint8_t>(rights | value);
        }
    }
    position.set_castling_rights(rights);

    if (en_passant == "-") {
        position.set_en_passant_square(std::nullopt);
    } else {
        const auto square = parse_square(en_passant);
        if (!square || (rank_of(*square) != 2U && rank_of(*square) != 5U)) {
            return error("invalid FEN en-passant square");
        }
        position.set_en_passant_square(square);
    }

    const auto halfmove_value = parse_integer<std::uint16_t>(halfmove);
    const auto fullmove_value = parse_integer<std::uint16_t>(fullmove);
    if (!halfmove_value || !fullmove_value || *fullmove_value == 0U) {
        return error("invalid FEN move counters");
    }
    position.set_halfmove_clock(*halfmove_value);
    position.set_fullmove_number(*fullmove_value);
    position.rebuild_key();
    position.initialize_history();
    return position;
}

std::string Position::fen() const {
    std::ostringstream output;
    for (int rank = 7; rank >= 0; --rank) {
        int empty_squares = 0;
        for (int file = 0; file < 8; ++file) {
            const auto square = make_square(static_cast<std::uint8_t>(file),
                                            static_cast<std::uint8_t>(rank));
            const auto piece = piece_at(square);
            if (piece == Piece::Empty) {
                ++empty_squares;
                continue;
            }
            if (empty_squares != 0) {
                output << empty_squares;
                empty_squares = 0;
            }
            output << piece_to_char(piece);
        }
        if (empty_squares != 0) {
            output << empty_squares;
        }
        if (rank != 0) {
            output << '/';
        }
    }

    output << (side_to_move_ == Color::White ? " w " : " b ");
    if (castling_rights_ == 0U) {
        output << '-';
    } else {
        if ((castling_rights_ & WhiteKingSide) != 0U) output << 'K';
        if ((castling_rights_ & WhiteQueenSide) != 0U) output << 'Q';
        if ((castling_rights_ & BlackKingSide) != 0U) output << 'k';
        if ((castling_rights_ & BlackQueenSide) != 0U) output << 'q';
    }

    output << ' ';
    if (!en_passant_square_) {
        output << '-';
    } else {
        const auto square = *en_passant_square_;
        output << static_cast<char>('a' + file_of(square))
               << static_cast<char>('1' + rank_of(square));
    }
    output << ' ' << halfmove_clock_ << ' ' << fullmove_number_;
    return output.str();
}

}  // namespace chess
