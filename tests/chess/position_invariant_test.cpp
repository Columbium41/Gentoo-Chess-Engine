#include <cassert>
#include <cstdint>
#include <string>
#include <variant>
#include <vector>

#include "chess/fen.hpp"
#include "chess/bitboard.hpp"
#include "chess/movegen.hpp"
#include "chess/zobrist.hpp"

namespace {

void assert_round_trip(const char* fen) {
    const auto result = chess::parse_fen(fen);
    assert(std::holds_alternative<chess::Position>(result));
    auto position = std::get<chess::Position>(result);
    const auto original_fen = position.fen();
    const auto original_key = position.key();
    const auto original_history_size = position.history().size();

    for (chess::Square square = 0; square < 64U; ++square) {
        const auto piece = position.piece_at(square);
        if (piece == chess::Piece::Empty) {
            continue;
        }
        assert((position.pieces(chess::piece_color(piece),
                                chess::piece_type(piece)) &
                chess::square_bit(square)) != 0);
        assert((position.occupancy(chess::piece_color(piece)) &
                chess::square_bit(square)) != 0);
        assert((position.occupancy() & chess::square_bit(square)) != 0);
    }

    const auto moves = chess::generate_legal_moves(position);
    for (std::uint16_t index = 0; index < moves.size; ++index) {
        chess::StateInfo state;
        chess::make_move(position, moves.moves[index], state);
        assert(position.key() == chess::compute_zobrist(position));
        chess::unmake_move(position, moves.moves[index], state);
        assert(position.fen() == original_fen);
        assert(position.key() == original_key);
        assert(position.history().size() == original_history_size);
    }
}

chess::Move move(chess::Square from, chess::Square to) {
    return chess::Move{from, to, chess::PieceType::None, chess::MoveFlag::Quiet};
}

bool same_move(const chess::Move& lhs, const chess::Move& rhs) {
    return lhs.from == rhs.from && lhs.to == rhs.to &&
           lhs.promotion == rhs.promotion && lhs.flag == rhs.flag;
}

void assert_mutable_generation_restores_position() {
    auto position = chess::Position::startpos();
    const chess::Move e2e4{
        chess::make_square(4, 1), chess::make_square(4, 3),
        chess::PieceType::None, chess::MoveFlag::Quiet};
    chess::StateInfo state;
    chess::make_move(position, e2e4, state);

    const auto original_fen = position.fen();
    const auto original_key = position.key();
    const auto original_history = position.history();

    using MutableGenerator = chess::MoveList (*)(chess::Position&);
    const auto mutable_generator =
        static_cast<MutableGenerator>(&chess::generate_legal_moves);
    const auto mutable_moves = mutable_generator(position);

    const auto& const_position = static_cast<const chess::Position&>(position);
    const auto const_moves = chess::generate_legal_moves(const_position);
    assert(mutable_moves.size == const_moves.size);
    for (std::uint16_t index = 0; index < mutable_moves.size; ++index) {
        assert(same_move(mutable_moves.moves[index],
                         const_moves.moves[index]));
    }

    assert(position.fen() == original_fen);
    assert(position.key() == original_key);
    assert(position.history() == original_history);
}

void assert_attack_detection() {
    auto position = chess::Position::empty();

    const auto d4 = chess::make_square(3, 3);
    position.set_piece(d4, chess::Piece::WhitePawn);
    assert(chess::is_square_attacked(
        position, chess::make_square(2, 4), chess::Color::White));
    assert(chess::is_square_attacked(
        position, chess::make_square(4, 4), chess::Color::White));
    assert(!chess::is_square_attacked(
        position, chess::make_square(2, 2), chess::Color::White));

    position.set_piece(d4, chess::Piece::BlackPawn);
    assert(chess::is_square_attacked(
        position, chess::make_square(2, 2), chess::Color::Black));
    assert(chess::is_square_attacked(
        position, chess::make_square(4, 2), chess::Color::Black));
    assert(!chess::is_square_attacked(
        position, chess::make_square(2, 4), chess::Color::Black));

    position = chess::Position::empty();
    position.set_piece(chess::make_square(1, 0), chess::Piece::WhiteKnight);
    assert(chess::is_square_attacked(
        position, chess::make_square(0, 2), chess::Color::White));
    assert(chess::is_square_attacked(
        position, chess::make_square(2, 2), chess::Color::White));
    assert(!chess::is_square_attacked(
        position, chess::make_square(3, 3), chess::Color::White));

    position.set_piece(chess::make_square(7, 7), chess::Piece::BlackKing);
    assert(chess::is_square_attacked(
        position, chess::make_square(6, 6), chess::Color::Black));
    assert(chess::is_square_attacked(
        position, chess::make_square(7, 6), chess::Color::Black));
    assert(!chess::is_square_attacked(
        position, chess::make_square(5, 5), chess::Color::Black));

    position = chess::Position::empty();
    position.set_piece(chess::make_square(0, 3), chess::Piece::WhiteRook);
    assert(chess::is_square_attacked(
        position, chess::make_square(7, 3), chess::Color::White));
    assert(chess::is_square_attacked(
        position, chess::make_square(0, 7), chess::Color::White));
    assert(!chess::is_square_attacked(
        position, chess::make_square(7, 7), chess::Color::White));

    position.set_piece(chess::make_square(4, 3), chess::Piece::BlackPawn);
    assert(!chess::is_square_attacked(
        position, chess::make_square(7, 3), chess::Color::White));
    position.clear_square(chess::make_square(4, 3));

    position.set_piece(chess::make_square(2, 2), chess::Piece::WhiteBishop);
    assert(chess::is_square_attacked(
        position, chess::make_square(7, 7), chess::Color::White));
    position.set_piece(chess::make_square(5, 5), chess::Piece::BlackPawn);
    assert(!chess::is_square_attacked(
        position, chess::make_square(7, 7), chess::Color::White));
    position.clear_square(chess::make_square(5, 5));

    position = chess::Position::empty();
    position.set_piece(chess::make_square(0, 0), chess::Piece::WhiteQueen);
    assert(chess::is_square_attacked(
        position, chess::make_square(7, 0), chess::Color::White));
    assert(chess::is_square_attacked(
        position, chess::make_square(7, 7), chess::Color::White));

    position = chess::Position::empty();
    position.set_piece(chess::make_square(4, 0), chess::Piece::WhiteKing);
    position.set_piece(chess::make_square(4, 7), chess::Piece::BlackRook);
    assert(position.in_check(chess::Color::White));
    position.set_piece(chess::make_square(4, 3), chess::Piece::WhitePawn);
    assert(!position.in_check(chess::Color::White));
    position.clear_square(chess::make_square(4, 0));
    assert(position.in_check(chess::Color::White));
}

}  // namespace

int main() {
    assert_round_trip(
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1");
    assert_round_trip("8/8/8/3pP3/8/8/8/4K2k w - d6 0 1");
    assert_round_trip("8/P6k/8/8/8/8/6K1/8 w - - 0 1");
    assert_mutable_generation_restores_position();
    assert_attack_detection();

    auto start = chess::Position::startpos();
    auto same_board_different_counters = start;
    same_board_different_counters.set_halfmove_clock(42);
    same_board_different_counters.set_fullmove_number(99);
    same_board_different_counters.rebuild_key();
    assert(same_board_different_counters.key() == start.key());

    auto different_side = start;
    different_side.set_side_to_move(chess::Color::Black);
    different_side.rebuild_key();
    assert(different_side.key() != start.key());

    auto different_castling = start;
    different_castling.set_castling_rights(0);
    different_castling.rebuild_key();
    assert(different_castling.key() != start.key());

    auto different_en_passant = start;
    different_en_passant.set_en_passant_square(chess::make_square(3, 2));
    different_en_passant.rebuild_key();
    assert(different_en_passant.key() != start.key());

    std::uint64_t random_state = 0x123456789ABCDEF0ULL;
    const auto next_random = [&random_state]() {
        random_state = random_state * 6364136223846793005ULL + 1ULL;
        return random_state;
    };
    for (int sequence = 0; sequence < 1000; ++sequence) {
        auto position = chess::Position::startpos();
        const auto original_fen = position.fen();
        const auto original_key = position.key();
        std::vector<chess::Move> moves;
        std::vector<chess::StateInfo> states;
        for (int ply = 0; ply < 32; ++ply) {
            const auto legal_moves = chess::generate_legal_moves(position);
            if (legal_moves.size == 0) {
                break;
            }
            const auto index = static_cast<std::uint16_t>(
                next_random() % legal_moves.size);
            moves.push_back(legal_moves.moves[index]);
            states.emplace_back();
            chess::make_move(position, moves.back(), states.back());
            assert(position.key() == chess::compute_zobrist(position));
        }
        for (std::size_t index = moves.size(); index > 0; --index) {
            chess::unmake_move(position, moves[index - 1], states[index - 1]);
        }
        assert(position.fen() == original_fen);
        assert(position.key() == original_key);
        assert(position.history().size() == 1U);
    }

    auto position = chess::Position::startpos();
    chess::StateInfo white_state;
    const auto white_double =
        move(chess::make_square(4, 1), chess::make_square(4, 3));
    chess::make_move(position, white_double, white_state);
    assert(position.halfmove_clock() == 0U);
    assert(position.fullmove_number() == 1U);
    assert(position.side_to_move() == chess::Color::Black);
    assert(position.en_passant_square() == chess::make_square(4, 2));

    chess::StateInfo black_state;
    const auto black_double =
        move(chess::make_square(4, 6), chess::make_square(4, 4));
    chess::make_move(position, black_double, black_state);
    assert(position.halfmove_clock() == 0U);
    assert(position.fullmove_number() == 2U);
    assert(position.side_to_move() == chess::Color::White);
    assert(position.en_passant_square() == chess::make_square(4, 5));

    chess::unmake_move(position, black_double, black_state);
    chess::unmake_move(position, white_double, white_state);
    assert(position.fen() == chess::Position::startpos().fen());

    position = chess::Position::startpos();
    std::vector<chess::StateInfo> repetition_states(8);
    const chess::Move repetition_moves[] = {
        move(chess::make_square(6, 0), chess::make_square(5, 2)),
        move(chess::make_square(6, 7), chess::make_square(5, 5)),
        move(chess::make_square(5, 2), chess::make_square(6, 0)),
        move(chess::make_square(5, 5), chess::make_square(6, 7)),
        move(chess::make_square(6, 0), chess::make_square(5, 2)),
        move(chess::make_square(6, 7), chess::make_square(5, 5)),
        move(chess::make_square(5, 2), chess::make_square(6, 0)),
        move(chess::make_square(5, 5), chess::make_square(6, 7)),
    };
    for (std::size_t index = 0; index < 8; ++index) {
        chess::make_move(position, repetition_moves[index],
                         repetition_states[index]);
    }
    assert(chess::is_threefold_repetition(position));
}
