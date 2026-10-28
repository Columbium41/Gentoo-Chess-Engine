#pragma once

// Clean-room reader for the Stockfish "binpack" training-data format.
//
// Written from the format description in nodchip/Stockfish docs/binpack.md
// and the MIT-licensed reference implementation by Tomasz Sobczyk,
// https://github.com/Sopel97/nnue_data_compress (src/compress_file.cpp,
// src/chess/Position.h, src/chess/Chess.h). This file follows the structure
// of that reference (compressed position, compressed stem move, per-piece
// move indices, 4-bit variable-length score deltas). No GPL code was used.
//
// Positions and moves are rebuilt with this engine's chess::Position and
// legal move generation: every decoded move is matched against the legal
// move list, so a malformed stream is reported instead of producing an
// illegal position.

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "chess/move.hpp"
#include "chess/movegen.hpp"
#include "chess/position.hpp"

namespace binpack {

inline constexpr std::size_t kChunkHeaderSize = 8;
inline constexpr std::size_t kStemSize = 32;
inline constexpr std::size_t kCompressedPositionSize = 24;
// Same guard as the reference: larger chunk sizes mean a malformed file.
inline constexpr std::uint32_t kMaxChunkSize = 100U * 1024U * 1024U;

class DecodeError : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

// The format's sign folding: the sign is stored in bit 0 and negative
// values have their value bits flipped. These are exact inverses.
std::uint16_t signed_to_unsigned(std::int16_t value) noexcept;
std::int16_t unsigned_to_signed(std::uint16_t value) noexcept;

// Bits used for an index into `count` choices (0 when count <= 1).
unsigned index_bits(std::uint64_t count) noexcept;

// Most-significant-bit-first reader over a byte span.
class BitReader {
public:
    BitReader(const std::uint8_t* data, std::size_t size) noexcept
        : data_(data), size_(size) {}

    // Reads `count` (at most 16) bits; throws DecodeError past the end.
    std::uint32_t read(unsigned count);
    // Variable-length value: blocks of `block_bits` value bits, each
    // followed by a continuation bit, least-significant block first.
    std::uint16_t read_vle(unsigned block_bits);
    std::size_t bytes_consumed() const noexcept { return (bit_ + 7U) / 8U; }

private:
    const std::uint8_t* data_;
    std::size_t size_;
    std::size_t bit_ = 0;
};

// Decodes the 24-byte compressed position (occupancy bitboard, big endian,
// then one nibble per occupied square in square order, low nibble first).
// Throws DecodeError for an invalid position.
chess::Position decode_position(const std::uint8_t* data, std::uint16_t ply,
                                std::uint16_t rule50);

// Clears the en-passant square unless a legal en-passant capture exists
// (the convention the binpack move encoding assumes). `legal` must be the
// legal moves of `position`. Returns whether the square was cleared.
bool normalize_en_passant(chess::Position& position,
                          const chess::MoveList& legal);

// Decodes the 16-bit stem move (2 bits type, 6 from, 6 to, 2 promotion).
chess::Move decode_stem_move(std::uint16_t packed,
                             const chess::MoveList& legal);

// Decodes one movetext move (piece index, then destination index).
chess::Move decode_movetext_move(const chess::Position& position,
                                 BitReader& reader,
                                 const chess::MoveList& legal);

bool is_capture(const chess::Position& position, chess::Move move) noexcept;
std::string move_to_uci(chess::Move move);

struct Entry {
    const chess::Position& position;
    const chess::MoveList& legal;
    chess::Move move;
    std::int16_t score;   // Stockfish internal units, side to move
    std::uint16_t ply;    // game ply
    std::int8_t result;   // -1, 0, 1 from the side to move
    std::uint64_t chain_offset;  // absolute file offset of the chain stem
    std::uint32_t index_in_chain;
};

struct ChunkResult {
    std::uint64_t chains = 0;
    std::uint64_t positions = 0;
    std::uint64_t trailing_bytes = 0;
    bool stopped = false;
};

namespace detail {
std::uint16_t read_be16(const std::uint8_t* data) noexcept;
}  // namespace detail

// Decodes every chain in one chunk payload, calling `visit(const Entry&)`
// for each position in file order; `visit` returns false to stop early.
// `payload_offset` is the absolute file offset of payload byte 0. Throws
// DecodeError for a malformed chain (entries before it were delivered).
template <typename Visitor>
ChunkResult decode_chunk(const std::uint8_t* data, std::size_t size,
                         std::uint64_t payload_offset, Visitor&& visit) {
    ChunkResult result;
    std::size_t offset = 0;
    while (offset + kStemSize + 2U <= size) {
        const std::uint8_t* stem = data + offset;
        const auto packed_move = detail::read_be16(stem + 24);
        auto score = unsigned_to_signed(detail::read_be16(stem + 26));
        const auto ply_and_result = detail::read_be16(stem + 28);
        auto ply = static_cast<std::uint16_t>(ply_and_result & 0x3FFFU);
        const auto raw_result = unsigned_to_signed(
            static_cast<std::uint16_t>(ply_and_result >> 14U));
        if (raw_result < -1 || raw_result > 1) {
            throw DecodeError("invalid game result");
        }
        auto game_result = static_cast<std::int8_t>(raw_result);
        const auto rule50 = detail::read_be16(stem + 30);
        const auto plies = detail::read_be16(stem + kStemSize);

        auto position = decode_position(stem, ply, rule50);
        auto legal = chess::generate_legal_moves(position);
        normalize_en_passant(position, legal);
        auto move = decode_stem_move(packed_move, legal);
        const auto chain_offset = payload_offset + offset;
        ++result.chains;
        ++result.positions;
        if (!visit(Entry{position, legal, move, score, ply, game_result,
                         chain_offset, 0})) {
            result.stopped = true;
            return result;
        }

        BitReader reader(stem + kStemSize + 2U, size - offset - kStemSize - 2U);
        auto last_score = static_cast<std::int16_t>(-score);
        for (std::uint32_t index = 1; index <= plies; ++index) {
            chess::StateInfo state;
            chess::make_move(position, move, state);
            legal = chess::generate_legal_moves(position);
            normalize_en_passant(position, legal);
            move = decode_movetext_move(position, reader, legal);
            const auto delta = unsigned_to_signed(reader.read_vle(4));
            score = static_cast<std::int16_t>(static_cast<std::uint16_t>(
                static_cast<std::uint16_t>(last_score) +
                static_cast<std::uint16_t>(delta)));
            last_score = static_cast<std::int16_t>(-score);
            ++ply;
            game_result = static_cast<std::int8_t>(-game_result);
            ++result.positions;
            if (!visit(Entry{position, legal, move, score, ply, game_result,
                             chain_offset, index})) {
                result.stopped = true;
                return result;
            }
        }
        offset += kStemSize + 2U + reader.bytes_consumed();
    }
    result.trailing_bytes = size - offset;
    return result;
}

}  // namespace binpack
