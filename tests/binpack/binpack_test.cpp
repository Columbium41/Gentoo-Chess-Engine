// Self-contained checks for the binpack reader: sign folding, bit reading,
// and hand-encoded chains whose bits were worked out from the format
// description (see tools/binpack/binpack.hpp).

#include <cassert>
#include <cstdint>
#include <iostream>
#include <string>
#include <variant>
#include <vector>

#include "binpack.hpp"
#include "chess/fen.hpp"

namespace {

chess::Position from_fen(const std::string& fen) {
    auto parsed = chess::parse_fen(fen);
    assert(std::holds_alternative<chess::Position>(parsed));
    return std::get<chess::Position>(parsed);
}

// Test-side encoder for the 24-byte compressed position.
std::vector<std::uint8_t> compress(const chess::Position& position) {
    std::vector<std::uint8_t> bytes(24, 0);
    const auto occupied = position.occupancy();
    for (int index = 0; index < 8; ++index) {
        bytes[static_cast<std::size_t>(index)] =
            static_cast<std::uint8_t>(occupied >> (56 - 8 * index));
    }
    int nibble_index = 0;
    for (chess::Square square = 0; square < 64U; ++square) {
        const auto piece = position.piece_at(square);
        if (piece == chess::Piece::Empty) continue;
        const auto type = chess::piece_type(piece);
        const auto black = chess::piece_color(piece) == chess::Color::Black;
        auto nibble = static_cast<unsigned>((static_cast<unsigned>(type) - 1U) * 2U +
                                            (black ? 1U : 0U));
        const auto rights = position.castling_rights();
        if (type == chess::PieceType::King && black &&
            position.side_to_move() == chess::Color::Black) {
            nibble = 15;
        } else if (type == chess::PieceType::Rook &&
                   ((square == 0 && (rights & chess::WhiteQueenSide)) ||
                    (square == 7 && (rights & chess::WhiteKingSide)))) {
            nibble = 13;
        } else if (type == chess::PieceType::Rook &&
                   ((square == 56 && (rights & chess::BlackQueenSide)) ||
                    (square == 63 && (rights & chess::BlackKingSide)))) {
            nibble = 14;
        } else if (type == chess::PieceType::Pawn && position.en_passant_square()) {
            const auto ep = *position.en_passant_square();
            if (square == (black ? ep - 8U : ep + 8U)) nibble = 12;
        }
        auto& byte = bytes[static_cast<std::size_t>(8 + nibble_index / 2)];
        byte = static_cast<std::uint8_t>(byte | (nibble_index % 2 == 0 ? nibble : nibble << 4U));
        ++nibble_index;
    }
    return bytes;
}

void push_be16(std::vector<std::uint8_t>& out, std::uint16_t value) {
    out.push_back(static_cast<std::uint8_t>(value >> 8U));
    out.push_back(static_cast<std::uint8_t>(value & 0xFFU));
}

void append_chain(std::vector<std::uint8_t>& out, const std::string& fen,
                  std::uint16_t stem_move, std::int16_t score, std::uint16_t ply,
                  std::int16_t result, std::uint16_t plies,
                  const std::vector<std::uint8_t>& movetext) {
    const auto stem = compress(from_fen(fen));
    out.insert(out.end(), stem.begin(), stem.end());
    push_be16(out, stem_move);
    push_be16(out, binpack::signed_to_unsigned(score));
    push_be16(out, static_cast<std::uint16_t>(
                       ply | (binpack::signed_to_unsigned(result) << 14U)));
    push_be16(out, 0);
    push_be16(out, plies);
    out.insert(out.end(), movetext.begin(), movetext.end());
}

std::uint16_t stem_move(unsigned type, unsigned from, unsigned to, unsigned promotion = 0) {
    return static_cast<std::uint16_t>((type << 14U) | (from << 8U) | (to << 2U) | promotion);
}

struct Seen {
    std::string fen;
    std::string move;
    int score;
    unsigned ply;
    int result;
    std::uint32_t index;
};

std::vector<Seen> decode(const std::vector<std::uint8_t>& payload) {
    std::vector<Seen> seen;
    binpack::decode_chunk(payload.data(), payload.size(), 8,
                          [&](const binpack::Entry& entry) {
                              seen.push_back({entry.position.fen(),
                                              binpack::move_to_uci(entry.move),
                                              entry.score, entry.ply, entry.result,
                                              entry.index_in_chain});
                              return true;
                          });
    return seen;
}

void test_sign_folding() {
    assert(binpack::signed_to_unsigned(0) == 0);
    assert(binpack::signed_to_unsigned(-1) == 1);
    assert(binpack::signed_to_unsigned(1) == 2);
    assert(binpack::signed_to_unsigned(-2) == 3);
    assert(binpack::signed_to_unsigned(2) == 4);
    for (int value = -32768; value <= 32767; ++value) {
        const auto narrow = static_cast<std::int16_t>(value);
        assert(binpack::unsigned_to_signed(binpack::signed_to_unsigned(narrow)) == narrow);
    }
    // Game results use the top two bits: 1 = loss, 2 = win, 3 is invalid.
    assert(binpack::unsigned_to_signed(1) == -1);
    assert(binpack::unsigned_to_signed(2) == 1);
}

void test_bits() {
    assert(binpack::index_bits(0) == 0 && binpack::index_bits(1) == 0);
    assert(binpack::index_bits(2) == 1 && binpack::index_bits(3) == 2);
    assert(binpack::index_bits(4) == 2 && binpack::index_bits(5) == 3);
    assert(binpack::index_bits(16) == 4 && binpack::index_bits(17) == 5);

    const std::uint8_t bytes[] = {0b10110010, 0b01000000};
    binpack::BitReader reader(bytes, sizeof bytes);
    assert(reader.read(0) == 0 && reader.bytes_consumed() == 0);
    assert(reader.read(3) == 0b101);
    assert(reader.read(5) == 0b10010);
    assert(reader.bytes_consumed() == 1);
    assert(reader.read(2) == 0b01);
    assert(reader.bytes_consumed() == 2);
    bool threw = false;
    try {
        (void)reader.read(7);
    } catch (const binpack::DecodeError&) {
        threw = true;
    }
    assert(threw);

    // 42 = 0b10'1010: block "1 1010" (continue), then "0 0010".
    const std::uint8_t vle[] = {0b11010000, 0b10000000};
    binpack::BitReader vle_reader(vle, sizeof vle);
    assert(vle_reader.read_vle(4) == 42);
    assert(vle_reader.bytes_consumed() == 2);
}

void test_opening_chain() {
    // 1. e4 e5 2. Nf3. Movetext bits, worked out by hand:
    //   e7e5: piece 4 of 16 black pieces "0100", destination 0 of {e5, e6} "0",
    //         score delta -25 + 20 = -5 -> folded 9 -> "0 1001";
    //   g1f3: piece 6 of 16 "0110", destination 1 of {e2, f3, h3} "01",
    //         delta 30 - 25 = 5 -> folded 10 -> "0 1010".
    // Bits: 0100 0 01001 0110 01 01010 -> 01000010 01011001 01010(000).
    std::vector<std::uint8_t> payload;
    append_chain(payload, "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
                 stem_move(0, 12, 28), 20, 0, 1, 2, {0b01000010, 0b01011001, 0b01010000});
    const auto seen = decode(payload);
    assert(seen.size() == 3);
    assert(seen[0].move == "e2e4" && seen[0].score == 20 && seen[0].result == 1);
    // No black pawn can take en passant, so the square is cleared.
    assert(seen[1].fen == "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1");
    assert(seen[1].move == "e7e5" && seen[1].score == -25 && seen[1].result == -1);
    assert(seen[1].ply == 1 && seen[1].index == 1);
    assert(seen[2].fen == "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq - 0 2");
    assert(seen[2].move == "g1f3" && seen[2].score == 30 && seen[2].result == 1);
}

void test_castling_chain() {
    // Stem move "king takes own rook" (type 2) is O-O.
    std::vector<std::uint8_t> stem_only;
    append_chain(stem_only, "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", stem_move(2, 4, 7),
                 0, 40, 0, 0, {});
    const auto castled = decode(stem_only);
    assert(castled.size() == 1 && castled[0].move == "e1g1");

    // Stem ...h7-h6, then O-O-O and ...O-O in the movetext.
    //   White: king is piece 1 of {a1, e1, h1} "01"; index 5 of 5 king
    //          squares + 2 castlings (3 bits) "101" = long castle; delta 0.
    //   Black: king is piece 2 of {h6, a8, e8, h8} "10"; index 6 "110" =
    //          short castle; delta 0.
    // Bits: 01 101 00000 10 110 00000 -> 01101000 00101100 0000(0000).
    std::vector<std::uint8_t> payload;
    append_chain(payload, "r3k2r/7p/8/8/8/8/8/R3K2R b KQkq - 0 1", stem_move(0, 55, 47),
                 0, 41, 0, 2, {0b01101000, 0b00101100, 0b00000000});
    const auto seen = decode(payload);
    assert(seen.size() == 3);
    assert(seen[0].move == "h7h6" && seen[0].ply == 41);
    assert(seen[1].move == "e1c1");
    assert(seen[1].fen == "r3k2r/8/7p/8/8/8/8/R3K2R w KQkq - 0 22");
    assert(seen[2].move == "e8g8");
    assert(seen[2].fen == "r3k2r/8/7p/8/8/8/8/2KR3R b kq - 1 22");
}

void test_en_passant_and_promotion() {
    // Stem e2-e4 lets the d4 pawn capture en passant (square kept).
    //   d4xe3: piece 0 of {d4, e8} "0", destination 1 of {d3, e3} "1", "00000";
    //   b7-b8=Q: piece 1 of {e1, b7} "1", one destination * 4 promotions
    //            (2 bits) index 3 = queen "11", "00000".
    // Bits: 0 1 00000 1 11 00000 -> 01000001 1100000(0).
    std::vector<std::uint8_t> payload;
    append_chain(payload, "4k3/1P6/8/8/3p4/8/4P3/4K3 w - - 0 1", stem_move(0, 12, 28),
                 0, 60, -1, 2, {0b01000001, 0b11000000});
    const auto seen = decode(payload);
    assert(seen.size() == 3);
    assert(seen[1].fen == "4k3/1P6/8/8/3pP3/8/8/4K3 b - e3 0 31");
    assert(seen[1].move == "d4e3" && seen[1].result == 1);
    assert(seen[2].move == "b7b8q" && seen[2].result == -1);
    assert(seen[2].fen == "4k3/1P6/8/8/8/4p3/8/4K3 w - - 0 32");
}

void test_errors() {
    // Truncated movetext.
    std::vector<std::uint8_t> payload;
    append_chain(payload, "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
                 stem_move(0, 12, 28), 0, 0, 0, 2, {0b01000010});
    bool threw = false;
    try {
        (void)decode(payload);
    } catch (const binpack::DecodeError&) {
        threw = true;
    }
    assert(threw);

    // Illegal stem move (e2-e5).
    payload.clear();
    append_chain(payload, "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
                 stem_move(0, 12, 36), 0, 0, 0, 0, {});
    threw = false;
    try {
        (void)decode(payload);
    } catch (const binpack::DecodeError&) {
        threw = true;
    }
    assert(threw);

    // Two white kings.
    std::vector<std::uint8_t> position(24, 0);
    position[7] = 0b00000011;  // a1, b1
    position[8] = 0xAA;        // white king, white king
    threw = false;
    try {
        (void)binpack::decode_position(position.data(), 0, 0);
    } catch (const binpack::DecodeError&) {
        threw = true;
    }
    assert(threw);
}

}  // namespace

int main() {
    test_sign_folding();
    test_bits();
    test_opening_chain();
    test_castling_chain();
    test_en_passant_and_promotion();
    test_errors();
    std::cout << "binpack tests passed\n";
    return 0;
}
