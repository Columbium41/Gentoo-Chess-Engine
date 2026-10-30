// NNUE weight format v3 (docs/nnue-v3-format.md): loader validation,
// HalfKAv2_hm feature indexing, int16 accumulator exactness, SIMD == scalar,
// the integer forward pass against an independent implementation written
// here from the spec, and search/UCI integration.
//
// `nnue_v3_test --bench NETWORK [ROUNDS]` instead times any network (v1, v2
// or v3): search-like child update + evaluate + restore, and evaluation
// alone, reporting evaluations per second of process CPU time.
#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include "chess/fen.hpp"
#include "chess/movegen.hpp"
#include "chess/position.hpp"
#include "eval/evaluator.hpp"
#include "nnue/accumulator.hpp"
#include "nnue/nnue.hpp"
#include "nnue/simd.hpp"
#include "nnue/v3.hpp"
#include "nnue/weight_file.hpp"
#include "search/search.hpp"
#include "uci/uci.hpp"

namespace {

using chess::Color;
using chess::Piece;

// splitmix64, portable.
struct Random {
    std::uint64_t state;

    std::uint64_t next() noexcept {
        std::uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31U);
    }
    std::int64_t range(std::int64_t low, std::int64_t high) noexcept {
        return low + static_cast<std::int64_t>(
                         next() % static_cast<std::uint64_t>(high - low + 1));
    }
};

chess::Position position_from_fen(const std::string& fen) {
    auto parsed = chess::parse_fen(fen);
    assert(std::holds_alternative<chess::Position>(parsed));
    return std::get<chess::Position>(parsed);
}

std::filesystem::path temp_path(const std::string& name) {
    return std::filesystem::temp_directory_path() /
           ("nnue_v3_test_" + std::to_string(std::time(nullptr)) + "_" + name);
}

std::vector<std::uint8_t> read_bytes(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(input),
            std::istreambuf_iterator<char>()};
}

void write_bytes(const std::filesystem::path& path,
                 const std::vector<std::uint8_t>& bytes) {
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    output.write(reinterpret_cast<const char*>(bytes.data()),
                 static_cast<std::streamsize>(bytes.size()));
}

std::uint32_t crc32(const std::uint8_t* data, std::size_t size) {
    std::uint32_t crc = 0xffffffffU;
    for (std::size_t index = 0; index < size; ++index) {
        crc ^= data[index];
        for (int bit = 0; bit < 8; ++bit) {
            crc = (crc >> 1) ^ (0xedb88320U & (0U - (crc & 1U)));
        }
    }
    return ~crc;
}

// Unsigned integer of the same size as T (T may be float).
template <class T>
using Bits = std::conditional_t<
    sizeof(T) == 1U, std::uint8_t,
    std::conditional_t<sizeof(T) == 2U, std::uint16_t,
                       std::conditional_t<sizeof(T) == 4U, std::uint32_t,
                                          std::uint64_t>>>;

template <class T>
T get_le(const std::vector<std::uint8_t>& bytes, std::size_t offset) {
    std::uint64_t value = 0;
    for (std::size_t byte = 0; byte < sizeof(T); ++byte) {
        value |= static_cast<std::uint64_t>(bytes[offset + byte]) << (8U * byte);
    }
    return std::bit_cast<T>(static_cast<Bits<T>>(value));
}

template <class T>
void put_le(std::vector<std::uint8_t>& bytes, std::size_t offset, T value) {
    const auto bits = static_cast<std::uint64_t>(
        std::bit_cast<Bits<T>>(value));
    for (std::size_t byte = 0; byte < sizeof(T); ++byte) {
        bytes[offset + byte] = static_cast<std::uint8_t>(bits >> (8U * byte));
    }
}

void fix_checksum(std::vector<std::uint8_t>& bytes) {
    put_le<std::uint32_t>(bytes, 48,
                          crc32(bytes.data() + 64, bytes.size() - 64U));
}

// ---- Independent implementation of spec sections 2, 4 and 5 ----
// Reads the file bytes itself and evaluates with int64 arithmetic, checking
// that every value stays in the range the spec promises.
struct ReferenceNetwork {
    std::size_t size = 0;
    std::size_t buckets = 0;
    float output_scale = 0.0F;
    std::vector<std::int16_t> bias;
    std::vector<std::int16_t> weight;
    struct Stack {
        std::array<std::int32_t, 16> b0{};
        std::vector<std::int8_t> w0;
        std::array<std::int32_t, 32> b1{};
        std::array<std::int8_t, 32 * 30> w1{};
        std::int32_t b2 = 0;
        std::array<std::int8_t, 32> w2{};
    };
    std::vector<Stack> stacks;
};

ReferenceNetwork read_reference(const std::filesystem::path& path) {
    const auto bytes = read_bytes(path);
    ReferenceNetwork net;
    assert(get_le<std::uint16_t>(bytes, 8) == 3U);
    net.size = get_le<std::uint16_t>(bytes, 20);
    net.buckets = get_le<std::uint16_t>(bytes, 26);
    net.output_scale = get_le<float>(bytes, 36);
    std::size_t at = 64;
    for (std::size_t j = 0; j < net.size; ++j, at += 2U) {
        net.bias.push_back(get_le<std::int16_t>(bytes, at));
    }
    net.weight.resize(22528U * net.size);
    for (auto& value : net.weight) {
        value = get_le<std::int16_t>(bytes, at);
        at += 2U;
    }
    net.stacks.resize(net.buckets);
    for (auto& stack : net.stacks) {
        for (auto& value : stack.b0) {
            value = get_le<std::int32_t>(bytes, at);
            at += 4U;
        }
        stack.w0.resize(16U * net.size);
        for (auto& value : stack.w0) {
            value = get_le<std::int8_t>(bytes, at++);
        }
        for (auto& value : stack.b1) {
            value = get_le<std::int32_t>(bytes, at);
            at += 4U;
        }
        for (auto& value : stack.w1) {
            value = get_le<std::int8_t>(bytes, at++);
        }
        stack.b2 = get_le<std::int32_t>(bytes, at);
        at += 4U;
        for (auto& value : stack.w2) {
            value = get_le<std::int8_t>(bytes, at++);
        }
    }
    assert(at == bytes.size());
    return net;
}

// How often each clamp region of spec section 5 occurs in reference
// evaluations, so the tests prove every branch is exercised.
struct Coverage {
    std::uint64_t h_negative = 0;
    std::uint64_t h_inside = 0;
    std::uint64_t h_above = 0;  // > 8128
    std::uint64_t g_low = 0;
    std::uint64_t g_inside = 0;
    std::uint64_t g_high = 0;
    std::uint64_t u_zero = 0;
    std::uint64_t u_positive = 0;
};
Coverage coverage;

std::int64_t clamp64(std::int64_t value, std::int64_t low, std::int64_t high) {
    return value < low ? low : (value > high ? high : value);
}

std::vector<std::int64_t> reference_accumulator(const ReferenceNetwork& net,
                                                const chess::Position& position,
                                                Color perspective) {
    int king = -1;
    for (int square = 0; square < 64; ++square) {
        if (position.piece_at(static_cast<chess::Square>(square)) ==
            chess::make_piece(perspective, chess::PieceType::King)) {
            king = square;
        }
    }
    assert(king >= 0);
    const int black = perspective == Color::Black ? 1 : 0;
    const int k = black ? (king ^ 56) : king;
    const int flip = (k & 7) >= 4 ? 7 : 0;
    const int kb = ((k ^ flip) >> 3) * 4 + ((k ^ flip) & 7);
    std::vector<std::int64_t> acc(net.bias.begin(), net.bias.end());
    for (int square = 0; square < 64; ++square) {
        const auto piece = position.piece_at(static_cast<chess::Square>(square));
        if (piece == Piece::Empty) {
            continue;
        }
        const int t = static_cast<int>(chess::piece_type(piece)) - 1;  // 0..5
        const bool own = chess::piece_color(piece) == perspective;
        const int plane = t == 5 ? 10 : t + (own ? 0 : 5);
        const int o = (black ? (square ^ 56) : square) ^ flip;
        const auto feature = static_cast<std::size_t>(kb * 704 + plane * 64 + o);
        for (std::size_t j = 0; j < net.size; ++j) {
            acc[j] += net.weight[feature * net.size + j];
        }
    }
    for (const auto value : acc) {
        assert(value >= -32768 && value <= 32767);
    }
    return acc;
}

std::int32_t reference_out(const ReferenceNetwork& net,
                           const chess::Position& position,
                           Color side_to_move) {
    const auto stm = reference_accumulator(net, position, side_to_move);
    const auto nstm =
        reference_accumulator(net, position, chess::opposite(side_to_move));
    const auto half = net.size / 2U;
    std::vector<std::int64_t> x;
    for (const auto* acc : {&stm, &nstm}) {
        for (std::size_t i = 0; i < half; ++i) {
            x.push_back((clamp64((*acc)[i], 0, 127) *
                         clamp64((*acc)[i + half], 0, 127)) >>
                        7);
            ++(x.back() == 0 ? coverage.u_zero : coverage.u_positive);
        }
    }
    const auto pieces = static_cast<std::size_t>(std::popcount(position.occupancy()));
    const auto bucket =
        std::min(net.buckets - 1U, (pieces - 2U + 1U) * net.buckets / 32U);
    const auto& stack = net.stacks[bucket];
    std::array<std::int64_t, 16> h{};
    for (std::size_t k = 0; k < 16U; ++k) {
        h[k] = stack.b0[k];
        for (std::size_t i = 0; i < net.size; ++i) {
            h[k] += static_cast<std::int64_t>(stack.w0[k * net.size + i]) * x[i];
        }
        assert(h[k] >= std::numeric_limits<std::int32_t>::min() &&
               h[k] <= std::numeric_limits<std::int32_t>::max());
    }
    std::array<std::int64_t, 30> z{};
    for (std::size_t k = 0; k < 15U; ++k) {
        ++(h[k] < 0 ? coverage.h_negative
                    : (h[k] > 8128 ? coverage.h_above : coverage.h_inside));
        const auto clipped = clamp64(h[k], 0, 8128);
        z[k] = (clipped * clipped) >> 19;
        // Arithmetic shift of a negative int32 equals floor division.
        const auto shifted = h[k] >= 0 ? h[k] / 64 : -((-h[k] + 63) / 64);
        z[15U + k] = clamp64(shifted, 0, 127);
        assert(z[k] >= 0 && z[k] <= 126);
    }
    std::int64_t out = stack.b2 + h[15];
    for (std::size_t m = 0; m < 32U; ++m) {
        std::int64_t sum = stack.b1[m];
        for (std::size_t k = 0; k < 30U; ++k) {
            sum += static_cast<std::int64_t>(stack.w1[m * 30U + k]) * z[k];
        }
        const auto shifted = sum >= 0 ? sum / 64 : -((-sum + 63) / 64);
        ++(shifted < 0 ? coverage.g_low
                       : (shifted > 127 ? coverage.g_high : coverage.g_inside));
        out += static_cast<std::int64_t>(stack.w2[m]) * clamp64(shifted, 0, 127);
    }
    assert(out >= std::numeric_limits<std::int32_t>::min() &&
           out <= std::numeric_limits<std::int32_t>::max());
    return static_cast<std::int32_t>(out);
}

// ---- 1. Loader validation ----

template <class Function>
void expect_load_error(const std::filesystem::path& path, Function mutate,
                       const std::string& fragment) {
    auto bytes = read_bytes(path);
    mutate(bytes);
    const auto bad = temp_path("bad.nnue");
    write_bytes(bad, bytes);
    bool threw = false;
    try {
        (void)nnue::WeightFile::load_network(bad);
    } catch (const std::exception& exception) {
        threw = true;
        const std::string message = exception.what();
        if (message.find(fragment) == std::string::npos) {
            std::cerr << "unexpected error: " << message << " (expected '"
                      << fragment << "')\n";
            assert(false);
        }
    }
    assert(threw);
    std::filesystem::remove(bad);
}

void check_loader() {
    const auto path = temp_path("loader.nnue");
    const auto network = nnue::v3::random_network(11, 32, 8);
    nnue::WeightFile::save_v3(path, network);

    const auto metadata = nnue::WeightFile::inspect(path);
    assert(metadata.version == 3U && metadata.feature_layout_id == 2U);
    assert(metadata.feature_count == 22528U);
    assert(metadata.accumulator_size == 32U && metadata.hidden_size == 32U);
    assert(metadata.output_buckets == 8U);
    assert(metadata.transformer_bits == 16U && metadata.dense_bits == 8U);
    assert(metadata.scales.transformer == 127.0F &&
           metadata.scales.dense == 64.0F);
    const auto size = std::filesystem::file_size(path);
    assert(size == 64U + metadata.payload_size);
    assert(metadata.payload_size ==
           (32U + 22528U * 32U) * 2U +
               8U * (16U * 4U + 16U * 32U + 32U * 4U + 32U * 30U + 4U + 32U));

    const auto loaded = nnue::WeightFile::load_v3(path);
    assert(loaded->ft_bias == network.ft_bias);
    assert(loaded->ft_weight == network.ft_weight);
    for (std::size_t bucket = 0; bucket < 8U; ++bucket) {
        const auto& a = loaded->stacks[bucket];
        const auto& b = network.stacks[bucket];
        assert(a.fc0_bias == b.fc0_bias && a.fc0_weight == b.fc0_weight);
        assert(a.fc1_bias == b.fc1_bias && a.fc1_weight == b.fc1_weight);
        assert(a.fc2_bias == b.fc2_bias && a.fc2_weight == b.fc2_weight);
    }
    const auto engine = nnue::WeightFile::load_network(path);
    assert(engine.v3() != nullptr);
    assert(engine.parameters().accumulator_size == 32U);
    assert(engine.parameters().output_buckets == 8U);
    assert(!engine.uses_integer_inference());
    // Float parameters do not exist for v3.
    bool threw = false;
    try {
        (void)nnue::WeightFile::load(path);
    } catch (const std::runtime_error&) {
        threw = true;
    }
    assert(threw);
    // A saved network round-trips byte for byte.
    const auto again = temp_path("again.nnue");
    nnue::WeightFile::save_v3(again, *loaded);
    assert(read_bytes(again) == read_bytes(path));
    std::filesystem::remove(again);

    using Bytes = std::vector<std::uint8_t>;
    expect_load_error(path, [](Bytes& b) { b.pop_back(); }, "truncated payload");
    expect_load_error(path, [](Bytes& b) { b.resize(40); }, "truncated");
    expect_load_error(path, [](Bytes& b) { b.push_back(0); },
                      "unexpected trailing data");
    expect_load_error(path, [](Bytes& b) { put_le<std::uint16_t>(b, 8, 4); },
                      "unsupported version");
    expect_load_error(path, [](Bytes& b) { put_le<std::uint32_t>(b, 12, 1); },
                      "unsupported feature layout");
    expect_load_error(path, [](Bytes& b) { put_le<std::uint32_t>(b, 16, 40960); },
                      "feature count");
    expect_load_error(path, [](Bytes& b) { put_le<std::uint16_t>(b, 20, 33); },
                      "accumulator size");
    expect_load_error(path, [](Bytes& b) { put_le<std::uint16_t>(b, 20, 2048); },
                      "accumulator size");
    expect_load_error(path, [](Bytes& b) { put_le<std::uint16_t>(b, 20, 64); },
                      "payload size does not match");
    expect_load_error(path, [](Bytes& b) { put_le<std::uint16_t>(b, 22, 16); },
                      "hidden size");
    expect_load_error(path, [](Bytes& b) { b[25] = 16; }, "quantization bits");
    expect_load_error(path, [](Bytes& b) { put_le<std::uint16_t>(b, 26, 0); },
                      "output bucket count");
    expect_load_error(path, [](Bytes& b) { put_le<std::uint16_t>(b, 26, 9); },
                      "output bucket count");
    expect_load_error(path, [](Bytes& b) { put_le<std::uint16_t>(b, 26, 4); },
                      "payload size does not match");
    expect_load_error(path, [](Bytes& b) { put_le<float>(b, 28, 128.0F); },
                      "scales");
    expect_load_error(path, [](Bytes& b) { put_le<float>(b, 36, -1.0F); },
                      "output scale");
    expect_load_error(path, [](Bytes& b) {
        put_le<std::uint64_t>(b, 40, get_le<std::uint64_t>(b, 40) + 2U);
    }, "payload size does not match");
    expect_load_error(path, [](Bytes& b) { b[60] = 1; }, "reserved");
    expect_load_error(path, [](Bytes& b) { b[64 + 100] ^= 1U; },
                      "checksum failure");
    expect_load_error(path, [](Bytes& b) { put_le<std::uint32_t>(b, 48, 0); },
                      "checksum failure");
    // Semantically invalid payloads with a valid checksum.
    const std::size_t stacks = 64U + (32U + 22528U * 32U) * 2U;
    expect_load_error(path, [&](Bytes& b) {
        b[stacks + 16U * 4U + 5U] = 0x80;  // fc0 weight -128
        fix_checksum(b);
    }, "-128");
    expect_load_error(path, [&](Bytes& b) {
        put_le<std::int32_t>(b, stacks, (1 << 28) + 1);  // fc0 bias
        fix_checksum(b);
    }, "bias magnitude");
    expect_load_error(path, [&](Bytes& b) {
        // Channel 3 of 32 features at 1100: 32 * 1100 > 32767.
        for (std::size_t feature = 0; feature < 32U; ++feature) {
            put_le<std::int16_t>(b, 64U + 64U + (feature * 32U + 3U) * 2U, 1100);
        }
        fix_checksum(b);
    }, "overflow int16");
    // Exactly at the bound loads: |bias| + 32 * 1023 = 32767 - 31 + |bias|.
    {
        auto bytes = read_bytes(path);
        put_le<std::int16_t>(bytes, 64U + 3U * 2U, 31);
        for (std::size_t feature = 0; feature < 32U; ++feature) {
            put_le<std::int16_t>(bytes, 64U + 64U + (feature * 32U + 3U) * 2U,
                                 1023);
        }
        // Other features of channel 3 must stay below 1023 in magnitude:
        // the random network uses |w| <= 64.
        fix_checksum(bytes);
        const auto edge = temp_path("edge.nnue");
        write_bytes(edge, bytes);
        (void)nnue::WeightFile::load_network(edge);
        std::filesystem::remove(edge);
    }
    std::filesystem::remove(path);
    std::cout << "loader: ok\n";
}

// ---- 2. Feature indexing ----

void check_features() {
    using nnue::v3::feature_index;
    using nnue::v3::king_frame;
    // White king e1: k = 4, mirrored (file >= 4) to d1, bucket 3, flip 7.
    const auto e1 = king_frame(Color::White, 4);
    assert(e1.bucket == 3U && e1.flip == 7U);
    // White king d1: bucket 3, no flip.
    const auto d1 = king_frame(Color::White, 3);
    assert(d1.bucket == 3U && d1.flip == 0U);
    // Own pawn e2 (12): plane 0; o = 12 ^ 7 = 11 with the e1 king.
    assert(feature_index(e1, Color::White, Piece::WhitePawn, 12) == 3U * 704U + 11U);
    assert(feature_index(d1, Color::White, Piece::WhitePawn, 12) == 3U * 704U + 12U);
    // Kings are plane 10: white king e1 itself and black king e8 (60).
    assert(feature_index(e1, Color::White, Piece::WhiteKing, 4) ==
           3U * 704U + 640U + 3U);
    assert(feature_index(e1, Color::White, Piece::BlackKing, 60) ==
           3U * 704U + 640U + 59U);
    // Their queen a1 with the white king on h8: k = 63, flip 7, k ^ 7 = 56,
    // bucket 7 * 4 = 28; plane 4 + 5 = 9; o = 0 ^ 7 = 7.
    const auto h8 = king_frame(Color::White, 63);
    assert(h8.bucket == 28U && h8.flip == 7U);
    assert(feature_index(h8, Color::White, Piece::BlackQueen, 0) ==
           28U * 704U + 9U * 64U + 7U);
    // Black perspective: black king e8 orients to e1 (4): bucket 3, flip 7.
    const auto e8 = king_frame(Color::Black, 60);
    assert(e8.bucket == 3U && e8.flip == 7U);
    // Own pawn e7 (52): orient 4 + 8 = 12, mirrored 11.
    assert(feature_index(e8, Color::Black, Piece::BlackPawn, 52) == 3U * 704U + 11U);
    // Their (white) pawn e2 (12): plane 5; orient 52, mirrored 51.
    assert(feature_index(e8, Color::Black, Piece::WhitePawn, 12) ==
           3U * 704U + 5U * 64U + 51U);
    // Their knight b1 (1) for black with king c8 (58): orient 2, no flip,
    // bucket 2; plane 6; o = 1 ^ 56 = 57.
    const auto c8 = king_frame(Color::Black, 58);
    assert(c8.bucket == 2U && c8.flip == 0U);
    assert(feature_index(c8, Color::Black, Piece::WhiteKnight, 1) ==
           2U * 704U + 6U * 64U + 57U);
    // Black king a1 (0): orient 56, bucket 28, no flip; own rook h1 (7):
    // plane 3, o = 63.
    const auto a1 = king_frame(Color::Black, 0);
    assert(a1.bucket == 28U && a1.flip == 0U);
    assert(feature_index(a1, Color::Black, Piece::BlackRook, 7) ==
           28U * 704U + 3U * 64U + 63U);
    // Mirror crossing at the e-file: every king square on files e-h shares
    // the bucket of its mirror image on files d-a, for both perspectives.
    for (chess::Square square = 0; square < 64U; ++square) {
        const auto mirror = static_cast<chess::Square>(square ^ 7U);
        for (const auto color : {Color::White, Color::Black}) {
            const auto frame = king_frame(color, square);
            assert(frame.bucket < 32U);
            assert(frame.bucket == king_frame(color, mirror).bucket);
            assert((frame.flip == 7U) == ((square & 7U) >= 4U));
        }
    }
    // Feature count bound.
    assert(feature_index(king_frame(Color::White, 59), Color::White,
                         Piece::WhiteKing, 59) < nnue::v3::kFeatureCount);
    std::cout << "features: ok\n";
}

// ---- 3. SIMD kernels against scalar ----

std::int16_t random_int16(Random& random) {
    switch (random.next() % 8U) {
    case 0:
        return std::numeric_limits<std::int16_t>::min();
    case 1:
        return std::numeric_limits<std::int16_t>::max();
    case 2:
        return 0;
    case 3:
        return static_cast<std::int16_t>(random.range(-200, 200));
    default:
        return static_cast<std::int16_t>(random.range(-32768, 32767));
    }
}

void check_kernels() {
    Random random{42};
    std::size_t checks = 0;
    // update_rows (dispatch) == update_rows_scalar, wrapping, every tail.
    for (std::size_t size = 1; size <= 1024U; size += (size < 300U ? 1U : 37U)) {
        std::vector<std::vector<std::int16_t>> rows(40, std::vector<std::int16_t>(size));
        for (auto& row : rows) {
            for (auto& value : row) {
                value = random_int16(random);
            }
        }
        std::vector<std::int16_t> in(size);
        for (auto& value : in) {
            value = random_int16(random);
        }
        const auto subs_count = static_cast<std::size_t>(random.range(0, 4));
        const auto adds_count = static_cast<std::size_t>(random.range(0, 34));
        std::vector<const std::int16_t*> subs;
        std::vector<const std::int16_t*> adds;
        for (std::size_t i = 0; i < subs_count; ++i) {
            subs.push_back(rows[i].data());
        }
        for (std::size_t i = 0; i < adds_count; ++i) {
            adds.push_back(rows[4U + i].data());
        }
        std::vector<std::int16_t> fast(size);
        std::vector<std::int16_t> slow(size);
        nnue::v3::update_rows(fast.data(), in.data(), subs.data(), subs_count,
                              adds.data(), adds_count, size);
        nnue::v3::update_rows_scalar(slow.data(), in.data(), subs.data(),
                                     subs_count, adds.data(), adds_count, size);
        assert(fast == slow);
        // In place.
        std::vector<std::int16_t> inplace = in;
        nnue::v3::update_rows(inplace.data(), inplace.data(), subs.data(),
                              subs_count, adds.data(), adds_count, size);
        assert(inplace == slow);
        ++checks;
    }
#if CHESS_NNUE_SIMD_KERNELS
    // pairwise_u8 against the formula.
    for (std::size_t half = 1; half <= 600U; ++half) {
        std::vector<std::int16_t> acc(2U * half);
        for (auto& value : acc) {
            value = random_int16(random);
        }
        std::vector<std::uint8_t> out(half, 0xAA);
        nnue::simd::pairwise_u8(acc.data(), half, out.data());
        for (std::size_t i = 0; i < half; ++i) {
            const int a = std::clamp<int>(acc[i], 0, 127);
            const int b = std::clamp<int>(acc[i + half], 0, 127);
            assert(out[i] == static_cast<std::uint8_t>((a * b) >> 7));
        }
        ++checks;
    }
    // affine_i8u8 against an int64 loop.
    for (const std::size_t rows : {1U, 3U, 4U, 5U, 16U, 32U}) {
        for (std::size_t cols = 32; cols <= 1024U; cols += 32U) {
            std::vector<std::int8_t> weights(rows * cols);
            for (auto& value : weights) {
                const auto pick = random.next() % 4U;
                value = static_cast<std::int8_t>(
                    pick == 0U ? 127 : (pick == 1U ? -127 : random.range(-127, 127)));
            }
            std::vector<std::uint8_t> x(cols);
            for (auto& value : x) {
                value = static_cast<std::uint8_t>(
                    random.next() % 3U == 0U ? 127 : random.range(0, 127));
            }
            std::vector<std::int32_t> bias(rows);
            for (auto& value : bias) {
                value = static_cast<std::int32_t>(random.range(-(1 << 28), 1 << 28));
            }
            std::vector<std::int32_t> out(rows);
            nnue::simd::affine_i8u8(weights.data(), bias.data(), x.data(), rows,
                                    cols, out.data());
            for (std::size_t r = 0; r < rows; ++r) {
                std::int64_t sum = bias[r];
                for (std::size_t c = 0; c < cols; ++c) {
                    sum += static_cast<std::int64_t>(weights[r * cols + c]) * x[c];
                }
                assert(out[r] == sum);
            }
            ++checks;
        }
    }
#endif
    std::cout << "kernels (" << nnue::simd::kName << "): " << checks
              << " checks ok\n";
}

// ---- 4. Networks: accumulator exactness, forward == reference ----

struct Stats {
    std::size_t nodes = 0;
    std::size_t king_moves = 0;
    std::size_t castles = 0;
    std::size_t en_passants = 0;
    std::size_t promotions = 0;
    std::size_t references = 0;
};

chess::Move pick_move(chess::Position& position, Random& random) {
    const auto moves = chess::generate_legal_moves(position);
    assert(moves.size > 0U);
    std::vector<chess::Move> special;
    for (std::size_t i = 0; i < moves.size; ++i) {
        const auto& move = moves.moves[i];
        if (move.flag == chess::MoveFlag::Castle ||
            move.flag == chess::MoveFlag::EnPassant ||
            move.flag == chess::MoveFlag::Promotion ||
            chess::piece_type(position.piece_at(move.from)) ==
                chess::PieceType::King) {
            special.push_back(move);
        }
    }
    if (!special.empty() && random.next() % 2U == 0U) {
        return special[random.next() % special.size()];
    }
    return moves.moves[random.next() % moves.size];
}

void check_node(const nnue::NnueNetwork& engine, const nnue::v3::Network& net,
                const ReferenceNetwork& reference,
                const nnue::Accumulator& accumulator,
                const chess::Position& position, Stats& stats, Random& random,
                bool deep) {
    ++stats.nodes;
    assert(accumulator.equals_rebuild(position));
    const auto side = position.side_to_move();
    const auto* stm = accumulator.v3_values(side).data();
    const auto* nstm = accumulator.v3_values(chess::opposite(side)).data();
    const auto bucket = nnue::output_bucket(accumulator.non_king_pieces(),
                                            net.output_buckets);
    const auto out = nnue::v3::forward(net, stm, nstm, bucket);
    assert(out == nnue::v3::forward_scalar(net, stm, nstm, bucket));
    assert(out == nnue::v3::evaluate_out(net, position));
    const float runtime = nnue::v3::runtime_units(net, out);
    assert(engine.evaluate_float(accumulator, side) == runtime);
    assert(engine.evaluate_float(position) == runtime);
    assert(nnue::reference_evaluate_float(engine, accumulator, side) == runtime);
    // Null move: the same accumulators with the other side to move.
    auto flipped = position;
    flipped.set_side_to_move(chess::opposite(side));
    flipped.set_en_passant_square(std::nullopt);
    const auto null_out = nnue::v3::forward(net, nstm, stm, bucket);
    assert(null_out == nnue::v3::evaluate_out(net, flipped));
    assert(engine.evaluate_float(accumulator, chess::opposite(side)) ==
           nnue::v3::runtime_units(net, null_out));
    if (deep || random.next() % 8U == 0U) {
        assert(out == reference_out(reference, position, side));
        assert(null_out == reference_out(reference, position, chess::opposite(side)));
        ++stats.references;
    }
}

void walk_network(std::size_t size, std::size_t buckets, std::uint64_t seed) {
    const auto path = temp_path("walk_" + std::to_string(size) + "_" +
                                std::to_string(buckets) + ".nnue");
    nnue::WeightFile::save_v3(path, nnue::v3::random_network(seed, size, buckets));
    const auto engine = std::make_shared<const nnue::NnueNetwork>(
        nnue::WeightFile::load_network(path));
    const auto reference = read_reference(path);
    std::filesystem::remove(path);
    const auto& net = *engine->v3();
    assert(net.accumulator_size == size && net.output_buckets == buckets);

    // forward == forward_scalar on arbitrary (extreme) accumulators.
    Random random{seed * 7919U + 1U};
    {
        std::vector<std::int16_t> a(size);
        std::vector<std::int16_t> b(size);
        for (int round = 0; round < 200; ++round) {
            for (std::size_t j = 0; j < size; ++j) {
                a[j] = random_int16(random);
                b[j] = random_int16(random);
            }
            const auto bucket = static_cast<std::size_t>(round) % buckets;
            assert(nnue::v3::forward(net, a.data(), b.data(), bucket) ==
                   nnue::v3::forward_scalar(net, a.data(), b.data(), bucket));
        }
    }

    const std::array<const char*, 7> starts{
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "4k3/1P6/8/8/8/8/6p1/4K3 w - - 0 1",
        "r3k2r/8/8/3pP3/8/8/8/R3K2R w KQkq d6 0 1",
    };
    // One accumulator reused across all games, so refresh-cache entries
    // carry over from unrelated positions, as in search.
    nnue::Accumulator accumulator(engine);
    accumulator.reserve_snapshots(64);
    Stats stats;
    const int games = size >= 512U ? 10 : 20;
    for (const auto* fen : starts) {
        for (int game = 0; game < games; ++game) {
            auto position = position_from_fen(fen);
            accumulator.rebuild(position);
            check_node(*engine, net, reference, accumulator, position, stats,
                       random, true);
            std::vector<std::pair<chess::Move, chess::StateInfo>> stack;
            for (int step = 0; step < 80; ++step) {
                const bool has_moves =
                    chess::generate_legal_moves(position).size > 0U;
                const bool deeper = has_moves && stack.size() < 30U &&
                                    (stack.empty() || random.next() % 3U != 0U);
                if (deeper && stack.empty() && random.next() % 4U == 0U) {
                    // Root-only lifecycle: Position-pair update, then the
                    // snapshot-less restore.
                    const auto move = pick_move(position, random);
                    const auto before = position;
                    chess::StateInfo state;
                    chess::make_move(position, move, state);
                    accumulator.update(before, move, position);
                    check_node(*engine, net, reference, accumulator, position,
                               stats, random, false);
                    chess::unmake_move(position, move, state);
                    accumulator.restore(position, move, state);
                    check_node(*engine, net, reference, accumulator, position,
                               stats, random, false);
                    continue;
                }
                if (deeper) {
                    const auto move = pick_move(position, random);
                    const auto moving = position.piece_at(move.from);
                    stats.king_moves +=
                        chess::piece_type(moving) == chess::PieceType::King;
                    stats.castles += move.flag == chess::MoveFlag::Castle;
                    stats.en_passants += move.flag == chess::MoveFlag::EnPassant;
                    stats.promotions += move.flag == chess::MoveFlag::Promotion;
                    stack.emplace_back(move, chess::StateInfo{});
                    chess::make_move(position, move, stack.back().second);
                    accumulator.update(position, move, stack.back().second);
                } else if (!stack.empty()) {
                    const auto [move, state] = stack.back();
                    stack.pop_back();
                    chess::unmake_move(position, move, state);
                    accumulator.restore(position, move, state);
                } else {
                    break;
                }
                check_node(*engine, net, reference, accumulator, position,
                           stats, random, false);
            }
        }
    }
    assert(coverage.h_negative > 0U && coverage.h_inside > 0U &&
           coverage.h_above > 0U && coverage.g_low > 0U &&
           coverage.g_inside > 0U && coverage.g_high > 0U &&
           coverage.u_zero > 0U && coverage.u_positive > 0U);
    coverage = Coverage{};
    assert(stats.king_moves > 0U && stats.castles > 0U &&
           stats.en_passants > 0U && stats.promotions > 0U);
    std::cout << "network L=" << size << " N=" << buckets << ": "
              << stats.nodes << " nodes (" << stats.king_moves
              << " king moves, " << stats.castles << " castles, "
              << stats.en_passants << " en passant, " << stats.promotions
              << " promotions), " << stats.references
              << " reference evaluations ok\n";
}

// ---- 5. Search and UCI ----

void check_search() {
    const auto path = temp_path("search.nnue");
    nnue::WeightFile::save_v3(path, nnue::v3::random_network(5, 64, 8));
    const auto network = std::make_shared<const nnue::NnueNetwork>(
        nnue::WeightFile::load_network(path));
    const eval::Evaluator evaluator(network);
    for (const char* fen :
         {"rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
          "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
          "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1"}) {
        const auto position = position_from_fen(fen);
        search::SearchLimits limits;
        limits.depth = 7;
        std::array<search::SearchResult, 2> results;
        for (auto& result : results) {
            search::SearchStorage storage;
            storage.set_position(position);
            storage.set_evaluator(&evaluator);
            search::search(storage, limits);
            result = storage.result();
        }
        assert(results[0].nodes == results[1].nodes);
        assert(results[0].score == results[1].score);
        assert(results[0].best_move.from == results[1].best_move.from &&
               results[0].best_move.to == results[1].best_move.to);
        assert(results[0].depth == 7);
        assert(!evaluator.nnue_failed() && evaluator.fallback_count() == 0U);
        // Lazy SMP with per-thread v3 accumulators.
        search::SearchStorage parallel;
        parallel.set_thread_count(3);
        parallel.set_position(position);
        parallel.set_evaluator(&evaluator);
        search::search(parallel, limits);
        assert(parallel.result().depth == 7);
        assert(!evaluator.nnue_failed() && evaluator.fallback_count() == 0U);
        std::cout << "search " << fen << ": depth 7, " << results[0].nodes
                  << " nodes, score " << results[0].score << '\n';
    }

    // UCI: NNUEFile with a v3 network, eval, and go.
    uci::UciController controller;
    std::istringstream input(
        "uci\nsetoption name NNUEFile value " + path.string() +
        "\nisready\nposition startpos moves e2e4\n" +
        "eval\ngo depth 5\nisready\nquit\n");
    std::ostringstream protocol;
    std::ostringstream diagnostics;
    assert(controller.run(input, protocol, diagnostics) == 0);
    const auto text = protocol.str();
    assert(text.find("info string evaluator nnue file") != std::string::npos);
    auto after = position_from_fen(
        "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1");
    const auto expected = network->evaluate(after);
    assert(text.find("info string eval raw_score " + std::to_string(expected) +
                     " units integer_runtime_score") != std::string::npos);
    assert(text.find("bestmove ") != std::string::npos);
    assert(diagnostics.str().find("nnue failure") == std::string::npos);
    std::filesystem::remove(path);
    std::cout << "uci: ok\n";
}

// ---- Benchmark ----

double cpu_seconds() {
    return static_cast<double>(std::clock()) / CLOCKS_PER_SEC;
}

int bench(const std::string& network_path, int rounds) {
    const auto network = std::make_shared<const nnue::NnueNetwork>(
        nnue::WeightFile::load_network(network_path));
    const std::array<const char*, 6> fens{
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "r1bq1rk1/pp3ppp/2n1pn2/3p4/3P4/2PBPN2/PP3PPP/R1BQ1RK1 w - - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "8/8/3k4/8/8/3K4/4P3/8 w - - 0 1"};
    nnue::Accumulator accumulator(network);
    accumulator.reserve_snapshots(64);
    double sink = 0.0;
    std::uint64_t children = 0;
    const double start = cpu_seconds();
    for (int round = 0; round < rounds; ++round) {
        for (const auto* fen : fens) {
            auto position = position_from_fen(fen);
            accumulator.rebuild(position);
            const auto moves = chess::generate_legal_moves(position);
            for (std::size_t i = 0; i < moves.size; ++i) {
                chess::StateInfo state;
                chess::make_move(position, moves.moves[i], state);
                accumulator.update(position, moves.moves[i], state);
                sink += network->evaluate_float(accumulator,
                                                position.side_to_move());
                chess::unmake_move(position, moves.moves[i], state);
                accumulator.restore(position, moves.moves[i], state);
                ++children;
            }
        }
    }
    const double update_seconds = cpu_seconds() - start;

    std::uint64_t evaluations = 0;
    const double eval_start = cpu_seconds();
    for (int round = 0; round < rounds; ++round) {
        for (const auto* fen : fens) {
            const auto position = position_from_fen(fen);
            accumulator.rebuild(position);
            for (int repeat = 0; repeat < 40; ++repeat) {
                sink += network->evaluate_float(accumulator,
                                                position.side_to_move());
                ++evaluations;
            }
        }
    }
    const double eval_seconds = cpu_seconds() - eval_start;
    std::cout << "bench " << network_path << " (" << nnue::simd::kName
              << "): update+evaluate+restore "
              << static_cast<double>(children) / update_seconds
              << " /s, evaluate only "
              << static_cast<double>(evaluations) / eval_seconds
              << " /s (sink " << sink << ")\n";
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc >= 3 && std::string(argv[1]) == "--bench") {
        return bench(argv[2], argc >= 4 ? std::stoi(argv[3]) : 200);
    }
    check_features();
    check_kernels();
    check_loader();
    std::uint64_t seed = 1;
    for (const std::size_t size : {16U, 32U, 512U, 1024U}) {
        for (const std::size_t buckets : {1U, 8U}) {
            walk_network(size, buckets, seed++);
        }
    }
    // Odd half widths and non-multiple-of-32 widths exercise kernel tails.
    walk_network(18, 3, 101);
    walk_network(100, 8, 102);
    check_search();
    std::cout << "PASS: nnue_v3\n";
    return 0;
}
