// NNUE SIMD kernels (nnue/simd.hpp) against naive exact references, and the
// integer inference of whole networks against independent recomputation.
//
// 1. Kernel checks (SIMD builds only): update_rows, clamp_inputs and
//    sparse_columns on random and extreme inputs, every size tail, compared
//    with plain int64 loops.
// 2. Network checks (every build): random games walked with the production
//    StateInfo update/restore lifecycle on one reused accumulator (so the
//    king-move refresh cache is refreshed from unrelated positions), plus
//    the Position-pair update and snapshot-less restore. At every node the
//    int32 accumulator must equal bias + active rows recomputed here, and
//    first_layer_sums must equal the exact int64 first layer recomputed
//    here, for both sides to move. Everything after the first layer is the
//    shared float code, so equal sums mean equal evaluations; a digest of
//    every evaluation's float bits is printed so SIMD and scalar
//    (-DCHESS_NNUE_SIMD=OFF) builds can be compared directly.
//
// `nnue_simd_test --bench NETWORK [ROUNDS]` instead times, search-like,
// the update/restore and the evaluation of every legal child of sample
// positions (see bench), in nanoseconds of process CPU time.
#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <iostream>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "chess/fen.hpp"
#include "chess/movegen.hpp"
#include "chess/position.hpp"
#include "nnue/accumulator.hpp"
#include "nnue/integer_network.hpp"
#include "nnue/nnue.hpp"
#include "nnue/simd.hpp"

namespace {

// splitmix64: portable, so the synthetic networks and games are the same on
// every platform and standard library.
struct Random {
    std::uint64_t state;

    std::uint64_t next() noexcept {
        std::uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30U)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27U)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31U);
    }
    // Uniform in [low, high] (bias is irrelevant here).
    std::int64_t range(std::int64_t low, std::int64_t high) noexcept {
        return low + static_cast<std::int64_t>(
                         next() % static_cast<std::uint64_t>(high - low + 1));
    }
};

std::int16_t random_int16(Random& random) {
    // A quarter of the values are the extremes or zero.
    switch (random.next() % 8U) {
    case 0:
        return std::numeric_limits<std::int16_t>::min();
    case 1:
        return std::numeric_limits<std::int16_t>::max();
    case 2:
        return 0;
    default:
        return static_cast<std::int16_t>(random.range(-32768, 32767));
    }
}

#if CHESS_NNUE_SIMD_KERNELS

constexpr std::array<std::size_t, 22> kSizes{
    1, 2, 3, 7, 8, 9, 15, 16, 17, 24, 31, 40, 63, 64, 65, 72, 128, 200, 256,
    264, 384, 512};

void check_update_rows(Random& random) {
    std::size_t checks = 0;
    for (const auto size : kSizes) {
        for (int trial = 0; trial < 40; ++trial) {
            const auto subs = static_cast<std::size_t>(
                trial < 30 ? random.range(0, 4) : random.range(0, 64));
            const auto adds = static_cast<std::size_t>(
                trial < 30 ? random.range(0, 4) : random.range(0, 64));
            std::vector<std::int32_t> in(size);
            for (auto& value : in) {
                // |value| + 128 * 32768 stays far below 2^31.
                value = static_cast<std::int32_t>(
                    random.range(-(1 << 22), 1 << 22));
            }
            std::vector<std::vector<std::int16_t>> rows(subs + adds);
            std::vector<const std::int16_t*> pointers;
            for (auto& row : rows) {
                row.resize(size);
                for (auto& value : row) {
                    value = random_int16(random);
                }
                pointers.push_back(row.data());
            }
            std::vector<std::int32_t> expected(size);
            for (std::size_t channel = 0; channel < size; ++channel) {
                std::int64_t value = in[channel];
                for (std::size_t row = 0; row < subs; ++row) {
                    value -= rows[row][channel];
                }
                for (std::size_t row = subs; row < subs + adds; ++row) {
                    value += rows[row][channel];
                }
                expected[channel] = static_cast<std::int32_t>(value);
            }
            std::vector<std::int32_t> out(size, -1);
            nnue::simd::update_rows(out.data(), in.data(), pointers.data(),
                                    subs, pointers.data() + subs, adds, size);
            assert(out == expected);
            // In place.
            nnue::simd::update_rows(in.data(), in.data(), pointers.data(),
                                    subs, pointers.data() + subs, adds, size);
            assert(in == expected);
            checks += 2U;
        }
    }
    std::cout << "kernel_update_rows\tchecks=" << checks << "\tpassed\n";
}

void check_clamp_inputs(Random& random) {
    constexpr std::array<std::int32_t, 14> kEdges{
        std::numeric_limits<std::int32_t>::min(),
        std::numeric_limits<std::int32_t>::max(),
        -32769, -32768, -32767, -1, 0, 1, 32766, 32767, 32768, 65535, 65536,
        -65536};
    constexpr std::array<std::int16_t, 6> kLimits{1, 2, 127, 255, 10000,
                                                  32767};
    std::size_t checks = 0;
    for (const auto size : kSizes) {
        for (const auto limit : kLimits) {
            for (int trial = 0; trial < 12; ++trial) {
                std::vector<std::int32_t> values(size);
                for (auto& value : values) {
                    switch (random.next() % 6U) {
                    case 0:
                        value = kEdges[random.next() % kEdges.size()];
                        break;
                    case 1:
                        value = static_cast<std::int32_t>(
                            limit + random.range(-2, 2));
                        break;
                    case 2:
                        value = 0;
                        break;
                    default:
                        value = static_cast<std::int32_t>(
                            random.range(-3 * limit, 3 * limit));
                    }
                }
                const auto offset =
                    static_cast<std::size_t>(random.range(0, 512));
                const auto start =
                    static_cast<std::size_t>(random.range(0, 512));
                std::vector<std::int16_t> expected_out(size);
                std::vector<std::uint16_t> expected_active;
                for (std::size_t index = 0; index < size; ++index) {
                    const auto clamped =
                        std::clamp<std::int32_t>(values[index], 0, limit);
                    expected_out[index] = static_cast<std::int16_t>(clamped);
                    if (clamped != 0) {
                        expected_active.push_back(
                            static_cast<std::uint16_t>(offset + index));
                    }
                }
                std::vector<std::uint16_t> active(
                    start + size + nnue::detail::kMaskBlock, 0xFFFF);
                std::vector<std::int16_t> active_values(active.size(), -1);
                const auto count = nnue::simd::clamp_inputs(
                    values.data(), size, limit, offset, active.data(),
                    active_values.data(), start);
                assert(count == start + expected_active.size());
                for (std::size_t index = 0; index < start; ++index) {
                    assert(active[index] == 0xFFFF);
                    assert(active_values[index] == -1);
                }
                for (std::size_t item = 0; item < expected_active.size();
                     ++item) {
                    const auto input = expected_active[item];
                    assert(active[start + item] == input);
                    assert(active_values[start + item] ==
                           expected_out[input - offset]);
                }
                ++checks;
            }
        }
    }
    std::cout << "kernel_clamp_inputs\tchecks=" << checks << "\tpassed\n";
}

void check_sparse_columns(Random& random) {
    constexpr auto kRows = nnue::simd::kColumnRows;
    constexpr std::size_t kInputs = 1024;
    std::vector<std::int16_t> columns(kInputs * kRows);
    std::size_t checks = 0;
    for (int trial = 0; trial < 400; ++trial) {
        for (auto& weight : columns) {
            weight = random_int16(random);
        }
        std::vector<std::int16_t> input(kInputs);
        for (auto& value : input) {
            const auto kind = random.next() % 4U;
            value = kind == 0U ? std::int16_t{32767}
                               : static_cast<std::int16_t>(
                                     random.range(0, kind == 1U ? 255 : 32767));
        }
        // Any order, repeats allowed: the kernel only sums. The values
        // array has clamp_inputs' slack, filled with junk the kernel must
        // ignore.
        const auto count = static_cast<std::size_t>(
            trial < 40 ? trial : random.range(0, 1024));
        std::vector<std::uint16_t> active(count + nnue::detail::kMaskBlock);
        std::vector<std::int16_t> values(active.size());
        for (std::size_t item = 0; item < active.size(); ++item) {
            active[item] =
                static_cast<std::uint16_t>(random.range(0, kInputs - 1));
            values[item] = item < count ? input[active[item]]
                                        : random_int16(random);
        }
        if (trial % 2 == 0) {
            std::sort(active.begin(),
                      active.begin() + static_cast<std::ptrdiff_t>(count));
            for (std::size_t item = 0; item < count; ++item) {
                values[item] = input[active[item]];
            }
        }
        std::array<std::uint32_t, kRows> out{};
        nnue::simd::sparse_columns(columns.data(), active.data(),
                                   values.data(), count, out.data());
        for (std::size_t row = 0; row < kRows; ++row) {
            std::int64_t sum = 0;
            for (std::size_t item = 0; item < count; ++item) {
                const auto index = active[item];
                sum += static_cast<std::int64_t>(columns[index * kRows + row]) *
                       input[index];
            }
            assert(out[row] == static_cast<std::uint32_t>(
                                   static_cast<std::uint64_t>(sum)));
        }
        ++checks;
    }
    std::cout << "kernel_sparse_columns\tchecks=" << checks << "\tpassed\n";
}

#endif  // CHESS_NNUE_SIMD_KERNELS

// Random v1/v2-style network: every value is int16 * 1e-4, so it runs
// integer inference.
nnue::NetworkParameters quantized_parameters(std::size_t size,
                                             std::size_t hidden,
                                             std::size_t buckets,
                                             int transformer_limit,
                                             int dense_limit,
                                             std::uint64_t seed) {
    Random random{seed};
    constexpr float kScale = 1.0e-4F;
    const auto values = [&](std::size_t count, int limit) {
        std::vector<float> result(count);
        for (auto& value : result) {
            value = static_cast<float>(random.range(-limit, limit)) * kScale;
        }
        return result;
    };
    nnue::NetworkParameters parameters;
    parameters.accumulator_size = size;
    parameters.hidden_size = hidden;
    parameters.output_buckets = buckets;
    parameters.transformer_scale = kScale;
    parameters.dense_scale = kScale;
    const auto features = parameters.feature_count;
    parameters.white_bias = values(size, 2000);
    parameters.black_bias = values(size, 2000);
    parameters.white_transformer = values(features * size, transformer_limit);
    parameters.black_transformer = values(features * size, transformer_limit);
    parameters.linear1 = values(buckets * hidden * size * 2U, dense_limit);
    parameters.linear1_bias = values(buckets * hidden, 2000);
    parameters.linear2 = values(buckets * hidden * hidden, 5000);
    parameters.linear2_bias = values(buckets * hidden, 2000);
    parameters.output = values(buckets * hidden, 5000);
    parameters.output_bias = 0.01F;
    if (buckets > 1U) {
        parameters.bucket_output_bias = values(buckets, 100);
    }
    parameters.output_scale = 100.0F;
    return parameters;
}

chess::Position position_from_fen(const char* fen) {
    const auto parsed = chess::parse_fen(fen);
    assert(std::holds_alternative<chess::Position>(parsed));
    return std::get<chess::Position>(parsed);
}

// HalfKP features of `perspective`, computed independently of the
// accumulator (feature_index does the argument checks).
std::vector<nnue::FeatureIndex> features_of(const chess::Position& position,
                                            chess::Color perspective) {
    const auto flip = [&](chess::Square square) {
        return perspective == chess::Color::White
                   ? square
                   : static_cast<chess::Square>(square ^ 56U);
    };
    chess::Square king = 64;
    for (chess::Square square = 0; square < 64U; ++square) {
        if (position.piece_at(square) ==
            chess::make_piece(perspective, chess::PieceType::King)) {
            king = square;
        }
    }
    assert(king < 64U);
    std::vector<nnue::FeatureIndex> features;
    for (chess::Square square = 0; square < 64U; ++square) {
        const auto piece = position.piece_at(square);
        if (piece == chess::Piece::Empty ||
            chess::piece_type(piece) == chess::PieceType::King) {
            continue;
        }
        features.push_back(nnue::feature_index(
            flip(king), chess::piece_color(piece) == perspective ? 0 : 1,
            chess::piece_type(piece), flip(square)));
    }
    return features;
}

struct Checker {
    const nnue::NnueNetwork& network;
    std::shared_ptr<const nnue::IntegerNetwork> integer;
    std::uint64_t digest = 0xCBF29CE484222325ULL;
    std::size_t nodes = 0;

    void mix(std::uint32_t bits) noexcept {
        for (int byte = 0; byte < 4; ++byte) {
            digest ^= (bits >> (8 * byte)) & 0xFFU;
            digest *= 0x100000001B3ULL;
        }
    }

    // Accumulator equals bias + active rows; first_layer_sums equals the
    // exact first layer; evaluations are digested.
    void check(const nnue::Accumulator& accumulator,
               const chess::Position& position) {
        const auto size = integer->accumulator_size;
        std::array<std::vector<std::int32_t>, 2> expected;
        for (const auto color : {chess::Color::White, chess::Color::Black}) {
            const auto perspective = chess::color_index(color);
            auto& values = expected[perspective];
            values.assign(integer->bias[perspective].begin(),
                          integer->bias[perspective].end());
            for (const auto feature : features_of(position, color)) {
                const auto* row = integer->transformer[perspective].data() +
                                  static_cast<std::size_t>(feature) * size;
                for (std::size_t channel = 0; channel < size; ++channel) {
                    values[channel] += row[channel];
                }
            }
            const auto actual = accumulator.integer_values(color);
            assert(actual.size() == size);
            assert(std::equal(actual.begin(), actual.end(), values.begin()));
        }
        const auto pieces = static_cast<std::size_t>(
            std::popcount(position.occupancy()) - 2);
        assert(accumulator.non_king_pieces() == pieces);
        const auto bucket = nnue::output_bucket(pieces, integer->output_buckets);
        constexpr auto kColumn = nnue::IntegerNetwork::kColumn;
        for (const auto side : {chess::Color::White, chess::Color::Black}) {
            const auto& first = expected[chess::color_index(side)];
            const auto& second =
                expected[chess::color_index(side == chess::Color::White
                                                ? chess::Color::Black
                                                : chess::Color::White)];
            std::array<std::int64_t, kColumn> want{};
            const auto* columns = integer->linear1_columns.data() +
                                  bucket * 2U * size * kColumn;
            for (std::size_t input = 0; input < 2U * size; ++input) {
                const auto value = std::clamp<std::int32_t>(
                    input < size ? first[input] : second[input - size], 0,
                    integer->input_limit);
                for (std::size_t row = 0; row < kColumn; ++row) {
                    want[row] += static_cast<std::int64_t>(
                                     columns[input * kColumn + row]) *
                                 value;
                }
            }
            std::array<std::int64_t, kColumn> got{};
            nnue::first_layer_sums(*integer, bucket, first.data(),
                                   second.data(), got.data());
            assert(got == want);
            const float score = network.evaluate_float(accumulator, side);
            std::uint32_t bits = 0;
            std::memcpy(&bits, &score, sizeof(bits));
            mix(bits);
        }
        // A fresh rebuild evaluates identically.
        assert(network.evaluate_float(position) ==
               network.evaluate_float(accumulator, position.side_to_move()));
        ++nodes;
    }
};

// Random games on one reused accumulator: walk down with StateInfo updates,
// sometimes back up a few plies and branch (sibling subtrees), and unwind
// fully at the end of each game.
void walk_games(Checker& checker, const std::vector<chess::Position>& roots,
                std::size_t games, std::size_t plies, std::uint64_t seed) {
    Random random{seed};
    nnue::Accumulator accumulator(checker.network);
    for (std::size_t game = 0; game < games; ++game) {
        auto position = roots[game % roots.size()];
        accumulator.rebuild(position);
        checker.check(accumulator, position);
        std::vector<std::pair<chess::Move, chess::StateInfo>> line;
        for (std::size_t step = 0; step < plies; ++step) {
            if (!line.empty() && random.next() % 6U == 0U) {
                const auto back = std::min<std::size_t>(
                    line.size(), static_cast<std::size_t>(random.range(1, 4)));
                for (std::size_t ply = 0; ply < back; ++ply) {
                    const auto [move, state] = line.back();
                    line.pop_back();
                    chess::unmake_move(position, move, state);
                    accumulator.restore(position, move, state);
                }
                checker.check(accumulator, position);
                continue;
            }
            const auto moves = chess::generate_legal_moves(position);
            if (moves.size == 0) {
                break;
            }
            const auto move = moves.moves[random.next() % moves.size];
            chess::StateInfo state;
            chess::make_move(position, move, state);
            accumulator.update(position, move, state);
            line.emplace_back(move, state);
            checker.check(accumulator, position);
        }
        while (!line.empty()) {
            const auto [move, state] = line.back();
            line.pop_back();
            chess::unmake_move(position, move, state);
            accumulator.restore(position, move, state);
        }
        checker.check(accumulator, position);
    }
    // Position-pair update at the root and the snapshot-less restore.
    for (std::size_t game = 0; game < 4U; ++game) {
        auto position = roots[game % roots.size()];
        accumulator.rebuild(position);
        for (std::size_t ply = 0; ply < 40U; ++ply) {
            const auto moves = chess::generate_legal_moves(position);
            if (moves.size == 0) {
                break;
            }
            const auto before = position;
            const auto move = moves.moves[random.next() % moves.size];
            chess::StateInfo state;
            chess::make_move(position, move, state);
            accumulator.update(before, move, position);
            checker.check(accumulator, position);
            chess::unmake_move(position, move, state);
            accumulator.restore(position, move, state);
            checker.check(accumulator, position);
            chess::make_move(position, move, state);
            accumulator.rebuild(position);
        }
    }
}

std::vector<chess::Position> roots() {
    return {
        chess::Position::startpos(),
        position_from_fen("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/"
                          "R3K2R w KQkq - 0 1"),
        position_from_fen("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1"),
        position_from_fen("r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/"
                          "R2Q1RK1 w kq - 0 1"),
        position_from_fen("n1n5/PPPk4/8/8/8/8/4Kppp/5N1N b - - 0 1"),
        position_from_fen("8/8/3k4/8/8/3K4/4P3/8 w - - 0 1"),
    };
}

void check_network(const char* name, const nnue::NnueNetwork& network,
                   std::size_t games) {
    assert(network.uses_integer_inference());
    Checker checker{network, nnue::IntegerNetwork::build(network.parameters())};
    assert(checker.integer != nullptr);
    walk_games(checker, roots(), games, 120, 0x5EED0000U + games);
    std::cout << name << "\tsize=" << checker.integer->accumulator_size
              << "\tbuckets=" << checker.integer->output_buckets
              << "\tmodular=" << (checker.integer->modular_halves ? 1 : 0)
              << "\tinput_limit=" << checker.integer->input_limit
              << "\tnodes=" << checker.nodes << "\tdigest=" << std::hex
              << checker.digest << std::dec << "\tpassed\n";
}

// Search-like timing: for every sample position (taken along random games),
// rebuild the accumulator, then visit each legal child: make, update,
// [evaluate], unmake, restore. Rounds that do less are subtracted to isolate
// each part. Process CPU time, so time descheduled by other load is
// excluded; medians over `rounds`.
int bench(const char* path, int rounds) {
    const auto network = nnue::NnueNetwork::load(path);
    std::vector<chess::Position> samples;
    Random random{12345};
    const auto starts = roots();
    for (std::size_t game = 0; game < 300U; ++game) {
        auto position = starts[game % starts.size()];
        for (int ply = 0; ply < 48; ++ply) {
            const auto moves = chess::generate_legal_moves(position);
            if (moves.size == 0) {
                break;
            }
            if (ply % 4 == 0) {
                samples.push_back(position);
            }
            chess::StateInfo state;
            chess::make_move(position, moves.moves[random.next() % moves.size],
                             state);
        }
    }
    std::size_t children = 0;
    std::size_t king_children = 0;
    std::vector<chess::MoveList> child_moves;
    for (auto& position : samples) {
        child_moves.push_back(chess::generate_legal_moves(position));
        children += child_moves.back().size;
        for (std::size_t index = 0; index < child_moves.back().size; ++index) {
            const auto from = child_moves.back().moves[index].from;
            king_children += chess::piece_type(position.piece_at(from)) ==
                                     chess::PieceType::King
                                 ? 1U
                                 : 0U;
        }
    }

    nnue::Accumulator accumulator(network);
    accumulator.reserve_snapshots(256);
    volatile int sink = 0;
    // mode 0: rebuild only; 1: + make/unmake; 2: + update/restore;
    // 3: + evaluate.
    const auto round = [&](int mode) {
        const std::clock_t started = std::clock();
        for (std::size_t index = 0; index < samples.size(); ++index) {
            auto& position = samples[index];
            accumulator.rebuild(position);
            if (mode == 0) {
                continue;
            }
            const auto& moves = child_moves[index];
            for (std::size_t move = 0; move < moves.size; ++move) {
                chess::StateInfo state;
                chess::make_move(position, moves.moves[move], state);
                if (mode >= 2) {
                    accumulator.update(position, moves.moves[move], state);
                }
                if (mode == 3) {
                    sink = sink + network.evaluate(accumulator,
                                                   position.side_to_move());
                }
                chess::unmake_move(position, moves.moves[move], state);
                if (mode >= 2) {
                    accumulator.restore(position, moves.moves[move], state);
                }
            }
        }
        return 1.0e9 * static_cast<double>(std::clock() - started) /
               CLOCKS_PER_SEC;
    };
    std::array<std::vector<double>, 4> times;
    for (int index = 0; index < rounds; ++index) {
        for (int mode = 0; mode < 4; ++mode) {
            times[static_cast<std::size_t>(mode)].push_back(round(mode));
        }
    }
    const auto median = [](std::vector<double> values) {
        std::sort(values.begin(), values.end());
        return values[values.size() / 2U];
    };
    const auto per_child = [&](int mode) {
        return median(times[static_cast<std::size_t>(mode)]) /
               static_cast<double>(children);
    };
    const double update_ns = per_child(2) - per_child(1);
    const double evaluate_ns = per_child(3) - per_child(2);
    const double nnue_ns = update_ns + evaluate_ns;
    std::cout << "bench\tsimd=" << nnue::simd::kName << "\tnetwork=" << path
              << "\tpositions=" << samples.size() << "\tchildren=" << children
              << "\tking_children=" << king_children
              << "\tupdate_restore_ns=" << update_ns
              << "\tevaluate_ns=" << evaluate_ns
              << "\tnnue_ns=" << nnue_ns
              << "\tnnue_evals_per_s=" << 1.0e9 / nnue_ns << '\n';
    return EXIT_SUCCESS;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc >= 3 && std::string(argv[1]) == "--bench") {
        return bench(argv[2], argc >= 4 ? std::atoi(argv[3]) : 15);
    }
    std::cout << "simd_kernels\t" << nnue::simd::kName << '\n';
#if CHESS_NNUE_SIMD_KERNELS
    Random random{0xC0FFEE};
    check_update_rows(random);
    check_clamp_inputs(random);
    check_sparse_columns(random);
#else
    std::cout << "kernel_checks\tskipped (scalar build)\n";
#endif

    {
        // 256 wide: the modular first layer.
        const auto network = nnue::NnueNetwork::from_parameters(
            quantized_parameters(256, 32, 1, 600, 3000, 23));
        check_network("synthetic_256", network, 30);
    }
    {
        // 8 output buckets (weight format v2 layout).
        const auto network = nnue::NnueNetwork::from_parameters(
            quantized_parameters(256, 32, 8, 600, 3000, 24));
        check_network("synthetic_256_b8", network, 30);
    }
    {
        // 512 wide with full-range linear1 weights: the chunked first layer.
        const auto network = nnue::NnueNetwork::from_parameters(
            quantized_parameters(512, 16, 1, 600, 32767, 29));
        check_network("synthetic_512_chunked", network, 12);
    }
    {
        // Width 108 = 64 + 5 * 8 + 4: every kernel's block, 8-channel and
        // single-channel paths.
        const auto network = nnue::NnueNetwork::from_parameters(
            quantized_parameters(108, 32, 2, 3000, 3000, 31));
        check_network("synthetic_108", network, 30);
    }
    const std::array<std::pair<const char*, const char*>, 3> real{{
        {"F-256-b8", NNUE_SIMD_TEST_F256B8},
        {"E-256", NNUE_SIMD_TEST_E256},
        {"D-512", NNUE_SIMD_TEST_D512},
    }};
    for (const auto& [name, path] : real) {
        if (!std::filesystem::is_regular_file(path)) {
            std::cout << name << "\tskipped (absent: " << path << ")\n";
            continue;
        }
        check_network(name, nnue::NnueNetwork::load(path), 30);
    }
    std::cout << "nnue_simd\tpassed\n";
    return EXIT_SUCCESS;
}
