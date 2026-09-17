#include <cassert>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <string>

#include "book/opening_book.hpp"
#include "chess/fen.hpp"
#include "chess/movegen.hpp"

namespace {

std::filesystem::path temporary_book_path(const char* name) {
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    return std::filesystem::temp_directory_path() /
           (std::string("chess-engine-") + name + "-" +
            std::to_string(stamp) + ".book");
}

void write_file(const std::filesystem::path& path, const char* contents) {
    std::ofstream output(path);
    assert(output);
    output << contents;
    assert(output);
}

void assert_special_move_round_trip(const chess::Position& original,
                                    const chess::Move& move,
                                    chess::Square first_square,
                                    chess::Piece first_piece,
                                    chess::Square second_square,
                                    chess::Piece second_piece) {
    auto position = original;
    const auto original_fen = position.fen();
    const auto original_key = position.key();
    const auto original_history = position.history();

    chess::StateInfo state;
    chess::make_move(position, move, state);
    assert(position.piece_at(first_square) == first_piece);
    assert(position.piece_at(second_square) == second_piece);
    chess::unmake_move(position, move, state);

    assert(position.fen() == original_fen);
    assert(position.key() == original_key);
    assert(position.history() == original_history);
}

bool contains_move(const chess::MoveList& moves, const chess::Move& wanted) {
    for (std::uint16_t index = 0; index < moves.size; ++index) {
        const auto move = moves.moves[index];
        if (move.from == wanted.from && move.to == wanted.to &&
            move.promotion == wanted.promotion) {
            return true;
        }
    }
    return false;
}

chess::Position position_from_fen(const char* fen) {
    const auto parsed = chess::parse_fen(fen);
    assert(std::holds_alternative<chess::Position>(parsed));
    return std::get<chess::Position>(parsed);
}

}  // namespace

int main() {
    const auto valid_path = temporary_book_path("valid");
    const auto malformed_path = temporary_book_path("malformed");
    const auto illegal_path = temporary_book_path("illegal");
    const auto tie_path = temporary_book_path("tie");
    const auto castling_path = temporary_book_path("castling");
    const auto en_passant_path = temporary_book_path("en-passant");
    const auto promotion_path = temporary_book_path("promotion");
    const auto invalid_weight_path = temporary_book_path("invalid-weight");
    const auto empty_path = temporary_book_path("empty");
    write_file(valid_path,
               "# chess-engine-book-v1\n"
               "\n"
               "   # comments after the header are ignored\n"
               "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -; e2e4; 100\n"
               "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -; d2d4; 50\n");
    write_file(malformed_path,
               "# chess-engine-book-v1\n"
               "this is not a book record\n");
    write_file(illegal_path,
               "# chess-engine-book-v1\n"
               "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -; e2e5; 200\n"
               "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -; d2d4; 50\n");
    write_file(tie_path,
               "# chess-engine-book-v1\n"
               "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -; d2d4; 50\n"
               "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -; e2e4; 50\n");
    write_file(castling_path,
               "# chess-engine-book-v1\n"
               "r3k2r/8/8/8/8/8/8/R3K2R w KQkq -; e1g1; 100\n");
    write_file(en_passant_path,
               "# chess-engine-book-v1\n"
               "8/8/8/3pP3/8/8/8/4K2k w - d6; e5d6; 100\n");
    write_file(promotion_path,
               "# chess-engine-book-v1\n"
               "4k3/P7/8/8/8/8/8/4K3 w - -; a7a8q; 65535\n");
    write_file(invalid_weight_path,
               "# chess-engine-book-v1\n"
               "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -; e2e4; 65536\n");
    write_file(empty_path, "# chess-engine-book-v1\n\n");

    book::OpeningBook opening_book;
    std::string error;
    assert(opening_book.load(valid_path, error));
    assert(opening_book.loaded());

    const auto start = chess::Position::startpos();
    const auto start_fen = start.fen();
    const auto start_key = start.key();
    const auto start_history = start.history();
    const auto selected = opening_book.choose(start);
    assert(selected.has_value());
    assert(selected->from == chess::make_square(4, 1));
    assert(selected->to == chess::make_square(4, 3));
    assert(contains_move(chess::generate_legal_moves(start), *selected));
    assert(start.fen() == start_fen);
    assert(start.key() == start_key);
    assert(start.history() == start_history);

    const auto missing = position_from_fen(
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1");
    assert(!opening_book.choose(missing).has_value());

    assert(!opening_book.load(malformed_path, error));
    assert(opening_book.choose(start).has_value());

    const auto normalized_start = position_from_fen(
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 37 99");
    assert(opening_book.choose(normalized_start).has_value());

    assert(opening_book.load(tie_path, error));
    const auto tie_selected = opening_book.choose(start);
    assert(tie_selected.has_value());
    assert(tie_selected->from == chess::make_square(3, 1));
    assert(tie_selected->to == chess::make_square(3, 3));

    assert(opening_book.load(illegal_path, error));
    const auto legal_fallback = opening_book.choose(start);
    assert(legal_fallback.has_value());
    assert(legal_fallback->from == chess::make_square(3, 1));
    assert(legal_fallback->to == chess::make_square(3, 3));

    assert(!opening_book.load(invalid_weight_path, error));
    assert(opening_book.choose(start).has_value());

    assert(opening_book.load(promotion_path, error));
    const auto promotion_position = position_from_fen(
        "4k3/P7/8/8/8/8/8/4K3 w - - 12 42");
    const auto promotion = opening_book.choose(promotion_position);
    assert(promotion.has_value());
    assert(promotion->from == chess::make_square(0, 6));
    assert(promotion->to == chess::make_square(0, 7));
    assert(promotion->promotion == chess::PieceType::Queen);
    assert(promotion->flag == chess::MoveFlag::Promotion);
    assert(contains_move(chess::generate_legal_moves(promotion_position),
                         *promotion));
    assert_special_move_round_trip(
        promotion_position, *promotion, chess::make_square(0, 7),
        chess::Piece::WhiteQueen, chess::make_square(0, 6),
        chess::Piece::Empty);

    assert(opening_book.load(castling_path, error));
    const auto castling_position = position_from_fen(
        "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 12 42");
    const auto castling = opening_book.choose(castling_position);
    assert(castling.has_value());
    assert(castling->flag == chess::MoveFlag::Castle);
    assert(contains_move(chess::generate_legal_moves(castling_position),
                         *castling));
    assert_special_move_round_trip(
        castling_position, *castling, chess::make_square(6, 0),
        chess::Piece::WhiteKing, chess::make_square(5, 0),
        chess::Piece::WhiteRook);

    assert(opening_book.load(en_passant_path, error));
    const auto en_passant_position = position_from_fen(
        "8/8/8/3pP3/8/8/8/4K2k w - d6 12 42");
    const auto en_passant = opening_book.choose(en_passant_position);
    assert(en_passant.has_value());
    assert(en_passant->flag == chess::MoveFlag::EnPassant);
    assert(contains_move(chess::generate_legal_moves(en_passant_position),
                         *en_passant));
    assert_special_move_round_trip(
        en_passant_position, *en_passant, chess::make_square(3, 5),
        chess::Piece::WhitePawn, chess::make_square(3, 4),
        chess::Piece::Empty);

    assert(opening_book.load(empty_path, error));
    assert(opening_book.loaded());
    assert(!opening_book.choose(start).has_value());

    opening_book.clear();
    assert(!opening_book.loaded());
    assert(!opening_book.choose(start).has_value());

    std::filesystem::remove(valid_path);
    std::filesystem::remove(malformed_path);
    std::filesystem::remove(illegal_path);
    std::filesystem::remove(tie_path);
    std::filesystem::remove(castling_path);
    std::filesystem::remove(en_passant_path);
    std::filesystem::remove(promotion_path);
    std::filesystem::remove(invalid_weight_path);
    std::filesystem::remove(empty_path);
}
