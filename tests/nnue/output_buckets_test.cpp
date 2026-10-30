// Output buckets (v2 weight files): bucket formula, hand-built v2 load and
// evaluation, per-bucket routing equal to the matching single-bucket network,
// float vs integer agreement, incremental accumulator agreement across
// bucket changes, and v2 header validation. v1 behaviour is covered by the
// unchanged weight_file, golden, and equivalence tests.

#include <algorithm>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "chess/fen.hpp"
#include "chess/movegen.hpp"
#include "chess/position.hpp"
#include "nnue/accumulator.hpp"
#include "nnue/integer_network.hpp"
#include "nnue/nnue.hpp"
#include "nnue/weight_file.hpp"

namespace {

chess::Position position_from_fen(std::string_view fen) {
    auto parsed = chess::parse_fen(fen);
    assert(std::holds_alternative<chess::Position>(parsed));
    return std::get<chess::Position>(std::move(parsed));
}

std::size_t non_king_pieces(const chess::Position& position) {
    std::size_t count = 0;
    for (chess::Square square = 0; square < 64U; ++square) {
        const auto piece = position.piece_at(square);
        if (piece != chess::Piece::Empty &&
            chess::piece_type(piece) != chess::PieceType::King) {
            ++count;
        }
    }
    return count;
}

std::filesystem::path temp_path(std::string_view name) {
    return std::filesystem::temp_directory_path() /
           (std::string("chess-engine-output-buckets-") + std::string(name));
}

std::vector<std::uint8_t> read_bytes(const std::filesystem::path& path) {
    std::ifstream input(path, std::ios::binary);
    assert(input);
    return {std::istreambuf_iterator<char>(input),
            std::istreambuf_iterator<char>()};
}

void write_bytes(const std::filesystem::path& path,
                 const std::vector<std::uint8_t>& bytes) {
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    output.write(reinterpret_cast<const char*>(bytes.data()),
                 static_cast<std::streamsize>(bytes.size()));
    assert(output);
}

bool load_rejected(const std::filesystem::path& path, std::string_view text) {
    try {
        static_cast<void>(nnue::WeightFile::load(path));
    } catch (const std::runtime_error& error) {
        return std::string_view(error.what()).find(text) !=
               std::string_view::npos;
    }
    return false;
}

void check_formula() {
    // 8 buckets: (popcount(occupied) - 1) / 4 with popcount = pieces + 2.
    for (std::size_t pieces = 0; pieces <= 30U; ++pieces) {
        assert(nnue::output_bucket(pieces, 8U) == (pieces + 2U - 1U) / 4U);
        assert(nnue::output_bucket(pieces, 1U) == 0U);
    }
    assert(nnue::output_bucket(0U, 8U) == 0U);   // bare kings
    assert(nnue::output_bucket(2U, 8U) == 0U);   // 4 pieces
    assert(nnue::output_bucket(3U, 8U) == 1U);   // 5 pieces
    assert(nnue::output_bucket(30U, 8U) == 7U);  // start position
    // Clamped for (illegal) boards with more than 32 pieces.
    assert(nnue::output_bucket(40U, 8U) == 7U);
    assert(nnue::output_bucket(30U, 4U) == 3U);
    assert(nnue::output_bucket(14U, 4U) == 1U);
}

// Zero transformer and dense weights; bucket b's output bias is b / 4, so the
// runtime score is 25 * bucket. All values are exact at scale 0.25, so the
// loaded network runs integer inference.
nnue::NetworkParameters bias_only_parameters() {
    nnue::NetworkParameters parameters;
    parameters.accumulator_size = 4;
    parameters.hidden_size = 2;
    parameters.output_buckets = 8;
    parameters.output_scale = 100.0F;
    const auto hidden = parameters.output_buckets * parameters.hidden_size;
    parameters.white_bias.assign(parameters.accumulator_size, 0.0F);
    parameters.black_bias.assign(parameters.accumulator_size, 0.0F);
    const auto transformer_size =
        parameters.feature_count * parameters.accumulator_size;
    parameters.white_transformer.assign(transformer_size, 0.0F);
    parameters.black_transformer.assign(transformer_size, 0.0F);
    parameters.linear1.assign(hidden * parameters.accumulator_size * 2U, 0.0F);
    parameters.linear1_bias.assign(hidden, 0.0F);
    parameters.linear2.assign(hidden * parameters.hidden_size, 0.0F);
    parameters.linear2_bias.assign(hidden, 0.0F);
    parameters.output.assign(hidden, 0.0F);
    for (std::size_t bucket = 0; bucket < parameters.output_buckets;
         ++bucket) {
        parameters.bucket_output_bias.push_back(
            static_cast<float>(bucket) * 0.25F);
    }
    return parameters;
}

void check_hand_built_file() {
    const auto path = temp_path("bias-only.nnue");
    nnue::WeightFile::save(path, bias_only_parameters(),
                           nnue::QuantizationScales{0.25F, 0.25F});
    const auto metadata = nnue::WeightFile::inspect(path);
    assert(metadata.version == nnue::kWeightFileBucketedVersion);
    assert(metadata.output_buckets == 8U);
    // v1 dense payload times 8 buckets, plus the v1 transformer payload.
    const std::size_t dense = 2U * 4U * 2U + 2U + 2U * 2U + 2U + 2U + 1U;
    const std::size_t transformer = 2U * 4U + 2U * nnue::kFeatureCount * 4U;
    assert(metadata.payload_size == (transformer + 8U * dense) * 2U);

    const auto bytes = read_bytes(path);
    assert(bytes[8] == 2U && bytes[9] == 0U);    // version 2
    assert(bytes[26] == 8U && bytes[27] == 0U);  // bucket count

    const auto loaded = nnue::WeightFile::load(path);
    assert(loaded.output_buckets == 8U);
    assert(loaded.bucket_output_bias.size() == 8U);
    assert(loaded.bucket_output_bias[3] == 0.75F);
    assert(loaded.output_bias == 0.0F);
    const auto network = nnue::NnueNetwork::from_parameters(loaded);
    assert(network.uses_integer_inference());
    // NnueNetwork::load detects the binary magic for v2 as for v1.
    const auto by_magic = nnue::NnueNetwork::load(path);
    assert(by_magic.parameters().output_buckets == 8U);

    const char* fens[] = {
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "8/8/8/8/8/8/1p6/K1k5 w - - 0 1",
        "8/8/8/8/8/8/1p6/K1k5 b - - 0 1",
        "4k3/8/8/8/8/8/8/4K3 w - - 0 1",
        "4k3/pp6/8/8/8/8/PP6/4K3 w - - 0 1",
        "r3k3/pppp4/8/8/8/8/PPPP4/R3K3 b - - 0 1",
        "r1bqk2r/pppp1ppp/2n2n2/4p3/4P3/2N2N2/PPPP1PPP/R1BQK2R w KQkq - 0 1",
    };
    for (const auto* fen : fens) {
        const auto position = position_from_fen(fen);
        const auto bucket = nnue::output_bucket(non_king_pieces(position), 8U);
        const auto expected = static_cast<nnue::Score>(25U * bucket);
        assert(network.evaluate(position) == expected);
        assert(by_magic.evaluate(position) == expected);
        nnue::Accumulator accumulator(network);
        accumulator.rebuild(position);
        assert(network.evaluate(accumulator, position.side_to_move()) ==
               expected);
        assert(nnue::reference_evaluate_float(network, accumulator,
                                              position.side_to_move()) ==
               static_cast<float>(expected));
    }
    assert(network.evaluate(position_from_fen(fens[0])) == 175);
    assert(network.evaluate(position_from_fen(fens[3])) == 0);

    // Saving the loaded parameters reproduces the file byte for byte.
    const auto copy_path = temp_path("bias-only-copy.nnue");
    nnue::WeightFile::save(copy_path, loaded,
                           nnue::QuantizationScales{0.25F, 0.25F});
    assert(read_bytes(copy_path) == bytes);
    std::filesystem::remove(copy_path);
    std::filesystem::remove(path);
}

void put_u16(std::vector<std::uint8_t>& bytes, std::size_t offset,
             std::uint16_t value) {
    bytes[offset] = static_cast<std::uint8_t>(value);
    bytes[offset + 1U] = static_cast<std::uint8_t>(value >> 8U);
}

void check_header_validation() {
    const auto path = temp_path("header.nnue");
    nnue::WeightFile::save(path, bias_only_parameters(),
                           nnue::QuantizationScales{0.25F, 0.25F});
    const auto good = read_bytes(path);
    const auto bad_path = temp_path("header-bad.nnue");

    for (const std::uint16_t buckets : {0, 1, 9, 65535}) {
        auto bytes = good;
        put_u16(bytes, 26U, buckets);
        write_bytes(bad_path, bytes);
        assert(load_rejected(bad_path, "output bucket count"));
    }
    // A v2 header claiming fewer buckets than its payload holds.
    auto fewer = good;
    put_u16(fewer, 26U, 4U);
    write_bytes(bad_path, fewer);
    assert(load_rejected(bad_path, "payload size does not match dimensions"));
    // The same payload read as v1 does not match v1 dimensions.
    auto as_v1 = good;
    put_u16(as_v1, 8U, 1U);
    write_bytes(bad_path, as_v1);
    assert(load_rejected(bad_path, "payload size does not match dimensions"));
    // Unknown versions are still rejected.
    auto v4 = good;
    put_u16(v4, 8U, 4U);
    write_bytes(bad_path, v4);
    assert(load_rejected(bad_path, "unsupported version"));
    // Version 3 requires the HalfKAv2_hm layout (tests/nnue/nnue_v3_test.cpp
    // covers v3 files).
    auto v3 = good;
    put_u16(v3, 8U, 3U);
    write_bytes(bad_path, v3);
    assert(load_rejected(bad_path, "unsupported feature layout"));
    std::filesystem::remove(bad_path);
    std::filesystem::remove(path);

    // A single-bucket network is written as v1 with the reserved field zero.
    auto single = bias_only_parameters();
    single.output_buckets = 1;
    single.linear1.resize(single.hidden_size * single.accumulator_size * 2U);
    single.linear1_bias.resize(single.hidden_size);
    single.linear2.resize(single.hidden_size * single.hidden_size);
    single.linear2_bias.resize(single.hidden_size);
    single.output.resize(single.hidden_size);
    single.bucket_output_bias.clear();
    single.output_bias = 0.5F;
    const auto single_path = temp_path("single.nnue");
    nnue::WeightFile::save(single_path, single,
                           nnue::QuantizationScales{0.25F, 0.25F});
    const auto single_bytes = read_bytes(single_path);
    assert(single_bytes[8] == 1U && single_bytes[9] == 0U);
    assert(single_bytes[26] == 0U && single_bytes[27] == 0U);
    const auto single_metadata = nnue::WeightFile::inspect(single_path);
    assert(single_metadata.version == nnue::kWeightFileVersion);
    assert(single_metadata.output_buckets == 1U);
    assert(nnue::WeightFile::load_network(single_path)
               .evaluate(chess::Position::startpos()) == 50);
    std::filesystem::remove(single_path);

    // Parameter validation: bias count must match the bucket count.
    auto mismatched = bias_only_parameters();
    mismatched.bucket_output_bias.pop_back();
    bool rejected = false;
    try {
        static_cast<void>(nnue::NnueNetwork::from_parameters(mismatched));
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    assert(rejected);
    auto too_many = bias_only_parameters();
    too_many.output_buckets = nnue::kMaxOutputBuckets + 1U;
    rejected = false;
    try {
        static_cast<void>(nnue::NnueNetwork::from_parameters(too_many));
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    assert(rejected);
    auto single_with_biases = single;
    single_with_biases.bucket_output_bias = {0.0F};
    rejected = false;
    try {
        static_cast<void>(
            nnue::NnueNetwork::from_parameters(single_with_biases));
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    assert(rejected);
}

// Random v2 network on the int16 grid at scale 1e-4 (the exporter's scale),
// so it runs integer inference.
nnue::NetworkParameters random_bucketed_parameters(std::size_t size,
                                                   std::size_t hidden,
                                                   std::size_t buckets,
                                                   unsigned seed) {
    std::mt19937 rng(seed);
    constexpr float kScale = 1.0e-4F;
    const auto values = [&](std::size_t count, int limit) {
        std::uniform_int_distribution<int> distribution(-limit, limit);
        std::vector<float> result(count);
        for (auto& value : result) {
            value = static_cast<float>(
                        static_cast<std::int16_t>(distribution(rng))) *
                    kScale;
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
    parameters.white_bias = values(size, 3000);
    parameters.black_bias = values(size, 3000);
    parameters.white_transformer = values(features * size, 1500);
    parameters.black_transformer = values(features * size, 1500);
    parameters.linear1 = values(buckets * hidden * size * 2U, 4000);
    parameters.linear1_bias = values(buckets * hidden, 2000);
    parameters.linear2 = values(buckets * hidden * hidden, 6000);
    parameters.linear2_bias = values(buckets * hidden, 2000);
    parameters.output = values(buckets * hidden, 6000);
    parameters.output_bias = 0.0F;
    parameters.bucket_output_bias = values(buckets, 3000);
    parameters.output_scale = 100.0F;
    return parameters;
}

// The single-bucket (v1) network made of bucket `bucket`'s dense stack.
nnue::NetworkParameters bucket_slice(const nnue::NetworkParameters& source,
                                     std::size_t bucket) {
    auto slice = source;
    const auto hidden = source.hidden_size;
    const auto inputs = 2U * source.accumulator_size;
    const auto take = [&](const std::vector<float>& values,
                          std::size_t width) {
        const auto begin = values.begin() +
                           static_cast<std::ptrdiff_t>(bucket * width);
        return std::vector<float>(begin,
                                  begin + static_cast<std::ptrdiff_t>(width));
    };
    slice.output_buckets = 1;
    slice.linear1 = take(source.linear1, hidden * inputs);
    slice.linear1_bias = take(source.linear1_bias, hidden);
    slice.linear2 = take(source.linear2, hidden * hidden);
    slice.linear2_bias = take(source.linear2_bias, hidden);
    slice.output = take(source.output, hidden);
    slice.output_bias = source.bucket_output_bias[bucket];
    slice.bucket_output_bias.clear();
    return slice;
}

nnue::NnueNetwork float_twin(const nnue::NetworkParameters& parameters) {
    auto copy = parameters;
    copy.transformer_scale = 0.0F;
    copy.dense_scale = 0.0F;
    auto network = nnue::NnueNetwork::from_parameters(std::move(copy));
    assert(!network.uses_integer_inference());
    return network;
}

// Positions from seeded random games: captures walk them through most
// buckets.
std::vector<chess::Position> sample_positions() {
    std::vector<chess::Position> positions;
    std::mt19937 rng(23);
    for (int game = 0; game < 24; ++game) {
        auto position = chess::Position::startpos();
        for (int ply = 0; ply < 300; ++ply) {
            const auto moves = chess::generate_legal_moves(position);
            if (moves.size == 0) {
                break;
            }
            if (ply % 7 == 0) {
                positions.push_back(position);
            }
            // Prefer captures so material falls quickly.
            const chess::Move* chosen = &moves.moves[rng() % moves.size];
            for (std::uint16_t index = 0; index < moves.size; ++index) {
                const auto& move = moves.moves[index];
                if (position.piece_at(move.to) !=
                        chess::Piece::Empty &&
                    rng() % 2U == 0U) {
                    chosen = &move;
                    break;
                }
            }
            chess::StateInfo state;
            chess::make_move(position, *chosen, state);
        }
    }
    positions.push_back(position_from_fen("4k3/8/8/8/8/8/8/4K3 w - - 0 1"));
    positions.push_back(position_from_fen("4k3/8/8/8/8/8/8/3QK3 b - - 0 1"));
    return positions;
}

void check_routing_and_agreement() {
    constexpr std::size_t kBuckets = 8;
    const auto parameters = random_bucketed_parameters(16, 8, kBuckets, 5);
    const auto network = nnue::NnueNetwork::from_parameters(parameters);
    assert(network.uses_integer_inference());
    const auto floating = float_twin(parameters);

    std::vector<nnue::NnueNetwork> slices;
    std::vector<nnue::NnueNetwork> float_slices;
    for (std::size_t bucket = 0; bucket < kBuckets; ++bucket) {
        const auto slice = bucket_slice(parameters, bucket);
        slices.push_back(nnue::NnueNetwork::from_parameters(slice));
        assert(slices.back().uses_integer_inference());
        float_slices.push_back(float_twin(slice));
    }

    std::vector<bool> seen(kBuckets, false);
    float max_difference = 0.0F;
    std::size_t distinct = 0;
    for (const auto& position : sample_positions()) {
        const auto bucket =
            nnue::output_bucket(non_king_pieces(position), kBuckets);
        seen[bucket] = true;
        // Bucket routing is exactly the single-bucket network of that stack,
        // on both the integer and the float path.
        const auto integer_score = network.evaluate_float(position);
        assert(integer_score == slices[bucket].evaluate_float(position));
        const auto float_score = floating.evaluate_float(position);
        assert(float_score == float_slices[bucket].evaluate_float(position));
        // The integer path agrees with float within the existing tolerance.
        const auto difference = std::fabs(integer_score - float_score);
        max_difference = std::max(max_difference, difference);
        assert(difference <=
               1.0e-3F * std::max(1.0F, std::fabs(float_score)));
        // A different bucket's stack gives a different score.
        const auto other = (bucket + 1U) % kBuckets;
        if (slices[other].evaluate_float(position) != integer_score) {
            ++distinct;
        }
        // Accumulator evaluation and the test-only reference agree.
        nnue::Accumulator accumulator(network);
        accumulator.rebuild(position);
        assert(network.evaluate_float(accumulator, position.side_to_move()) ==
               integer_score);
        const auto reference = nnue::reference_evaluate_float(
            network, accumulator, position.side_to_move());
        assert(std::fabs(reference - integer_score) <=
               1.0e-3F * std::max(1.0F, std::fabs(integer_score)));
    }
    std::size_t covered = 0;
    for (const bool bucket_seen : seen) {
        covered += bucket_seen ? 1U : 0U;
    }
    assert(covered >= 6U);
    assert(distinct > 0U);
    std::cout << "output buckets: " << covered
              << " buckets covered, max integer/float difference "
              << max_difference << '\n';

    // Save/load round trip keeps every value and score.
    const auto path = temp_path("random.nnue");
    nnue::WeightFile::save(path, parameters,
                           nnue::QuantizationScales{1.0e-4F, 1.0e-4F});
    const auto loaded = nnue::WeightFile::load_network(path);
    assert(loaded.uses_integer_inference());
    assert(loaded.parameters().linear1 == parameters.linear1);
    assert(loaded.parameters().bucket_output_bias ==
           parameters.bucket_output_bias);
    for (const auto& position : sample_positions()) {
        assert(loaded.evaluate_float(position) ==
               network.evaluate_float(position));
    }
    std::filesystem::remove(path);
}

// Incremental updates through captures change the bucket; the incremental
// score must equal a full refresh at every ply and after restore.
void check_incremental() {
    const auto parameters = random_bucketed_parameters(16, 8, 8, 9);
    for (const bool integer : {true, false}) {
        const auto network = integer
                                 ? nnue::NnueNetwork::from_parameters(parameters)
                                 : float_twin(parameters);
        assert(network.uses_integer_inference() == integer);
        std::mt19937 rng(31);
        for (int game = 0; game < 6; ++game) {
            auto position = chess::Position::startpos();
            nnue::Accumulator accumulator(network);
            accumulator.reserve_snapshots(512);
            accumulator.rebuild(position);
            std::vector<std::pair<chess::Move, chess::StateInfo>> line;
            std::vector<nnue::Score> scores;
            for (int ply = 0; ply < 160; ++ply) {
                const auto moves = chess::generate_legal_moves(position);
                if (moves.size == 0) {
                    break;
                }
                scores.push_back(
                    network.evaluate(accumulator, position.side_to_move()));
                assert(scores.back() == network.evaluate(position));
                const chess::Move* chosen = &moves.moves[rng() % moves.size];
                for (std::uint16_t index = 0; index < moves.size; ++index) {
                    if (position.piece_at(moves.moves[index].to) !=
                        chess::Piece::Empty) {
                        chosen = &moves.moves[index];
                        break;
                    }
                }
                line.emplace_back(*chosen, chess::StateInfo{});
                chess::make_move(position, *chosen, line.back().second);
                accumulator.update(position, *chosen, line.back().second);
                const auto incremental =
                    network.evaluate(accumulator, position.side_to_move());
                if (integer) {
                    assert(incremental == network.evaluate(position));
                } else {
                    assert(std::abs(incremental - network.evaluate(position)) <=
                           1);
                }
            }
            while (!line.empty()) {
                chess::unmake_move(position, line.back().first,
                                   line.back().second);
                accumulator.restore(position, line.back().first,
                                    line.back().second);
                line.pop_back();
                assert(network.evaluate(accumulator,
                                        position.side_to_move()) ==
                       scores[line.size()]);
            }
        }
    }
}

// The Position-pair update and the snapshot-less restore also track the
// bucket through captures.
void check_root_updates() {
    const auto network = nnue::NnueNetwork::from_parameters(
        random_bucketed_parameters(16, 8, 8, 19));
    std::mt19937 rng(37);
    auto position = chess::Position::startpos();
    nnue::Accumulator accumulator(network);
    accumulator.rebuild(position);
    for (int ply = 0; ply < 160; ++ply) {
        const auto moves = chess::generate_legal_moves(position);
        if (moves.size == 0) {
            break;
        }
        const chess::Move* chosen = &moves.moves[rng() % moves.size];
        for (std::uint16_t index = 0; index < moves.size; ++index) {
            if (position.piece_at(moves.moves[index].to) !=
                chess::Piece::Empty) {
                chosen = &moves.moves[index];
                break;
            }
        }
        const auto before = position;
        chess::StateInfo state;
        chess::make_move(position, *chosen, state);
        if (ply % 2 == 0) {
            accumulator.update(before, *chosen, position);
        } else {
            // Snapshot-less restore of a pair update, then redo it.
            accumulator.update(before, *chosen, position);
            accumulator.restore(before, *chosen, state);
            assert(accumulator.equals_rebuild(before));
            assert(network.evaluate(accumulator, before.side_to_move()) ==
                   network.evaluate(before));
            accumulator.update(before, *chosen, position);
        }
        assert(accumulator.equals_rebuild(position));
        assert(network.evaluate(accumulator, position.side_to_move()) ==
               network.evaluate(position));
    }
}

// A v2 network whose buckets are all copies of one v1 stack evaluates
// exactly like that v1 network, on the integer and the float path, by
// position and incrementally.
void check_identical_buckets_match_v1() {
    constexpr std::size_t kBuckets = 4;
    const auto single = bucket_slice(
        random_bucketed_parameters(32, 32, kBuckets, 13), 0);
    auto replicated = single;
    replicated.output_buckets = kBuckets;
    const auto repeat = [](const std::vector<float>& values) {
        std::vector<float> result;
        for (std::size_t copy = 0; copy < kBuckets; ++copy) {
            result.insert(result.end(), values.begin(), values.end());
        }
        return result;
    };
    replicated.linear1 = repeat(single.linear1);
    replicated.linear1_bias = repeat(single.linear1_bias);
    replicated.linear2 = repeat(single.linear2);
    replicated.linear2_bias = repeat(single.linear2_bias);
    replicated.output = repeat(single.output);
    replicated.output_bias = 0.0F;
    replicated.bucket_output_bias.assign(kBuckets, single.output_bias);

    for (const bool integer : {true, false}) {
        const auto v1 = integer ? nnue::NnueNetwork::from_parameters(single)
                                : float_twin(single);
        const auto v2 = integer
                            ? nnue::NnueNetwork::from_parameters(replicated)
                            : float_twin(replicated);
        assert(v1.uses_integer_inference() == integer);
        assert(v2.uses_integer_inference() == integer);
        for (const auto& position : sample_positions()) {
            assert(v2.evaluate_float(position) == v1.evaluate_float(position));
        }
        std::mt19937 rng(41);
        for (int game = 0; game < 4; ++game) {
            auto position = chess::Position::startpos();
            nnue::Accumulator first(v1);
            nnue::Accumulator second(v2);
            first.rebuild(position);
            second.rebuild(position);
            std::vector<std::pair<chess::Move, chess::StateInfo>> line;
            for (int ply = 0; ply < 120; ++ply) {
                const auto moves = chess::generate_legal_moves(position);
                if (moves.size == 0) {
                    break;
                }
                const auto& move = moves.moves[rng() % moves.size];
                line.emplace_back(move, chess::StateInfo{});
                chess::make_move(position, move, line.back().second);
                first.update(position, move, line.back().second);
                second.update(position, move, line.back().second);
                const auto side = position.side_to_move();
                assert(v2.evaluate_float(second, side) ==
                       v1.evaluate_float(first, side));
                assert(nnue::reference_evaluate_float(v2, second, side) ==
                       nnue::reference_evaluate_float(v1, first, side));
            }
        }
    }
}

// The modular first-layer form needs every bucket to pass its bound; one
// bucket with large weights sends the whole network to the chunked path,
// which still routes each position exactly to its bucket's stack.
void check_modular_fallback_per_bucket() {
    constexpr std::size_t kBuckets = 8;
    auto parameters = random_bucketed_parameters(16, 8, kBuckets, 17);
    const auto modular = nnue::IntegerNetwork::build(parameters);
    assert(modular != nullptr && modular->modular_halves);
    // Bucket 6: one row's first-half weights all 30000, so that half's
    // width is 16 * 30000 * 10000 > 2^32.
    const auto inputs = 2U * parameters.accumulator_size;
    const auto row = (6U * parameters.hidden_size + 2U) * inputs;
    for (std::size_t column = 0; column < parameters.accumulator_size;
         ++column) {
        parameters.linear1[row + column] = 30000.0F * 1.0e-4F;
    }
    const auto chunked = nnue::IntegerNetwork::build(parameters);
    assert(chunked != nullptr && !chunked->modular_halves);
    for (std::size_t bucket = 0; bucket < kBuckets; ++bucket) {
        const auto slice =
            nnue::IntegerNetwork::build(bucket_slice(parameters, bucket));
        assert(slice != nullptr && slice->modular_halves == (bucket != 6U));
    }

    const auto network = nnue::NnueNetwork::from_parameters(parameters);
    assert(network.uses_integer_inference());
    std::vector<nnue::NnueNetwork> slices;
    for (std::size_t bucket = 0; bucket < kBuckets; ++bucket) {
        slices.push_back(
            nnue::NnueNetwork::from_parameters(bucket_slice(parameters, bucket)));
    }
    for (const auto& position : sample_positions()) {
        const auto bucket =
            nnue::output_bucket(non_king_pieces(position), kBuckets);
        assert(network.evaluate_float(position) ==
               slices[bucket].evaluate_float(position));
    }
}

}  // namespace

int main() {
    check_formula();
    check_hand_built_file();
    check_header_validation();
    check_routing_and_agreement();
    check_incremental();
    check_root_updates();
    check_identical_buckets_match_v1();
    check_modular_fallback_per_bucket();
    std::cout << "output buckets test passed\n";
    return 0;
}
