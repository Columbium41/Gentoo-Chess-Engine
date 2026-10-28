// Converts a Stockfish binpack file into packed-dataset column files.
//
// Usage: binpack_convert --input FILE --output-dir DIR [options]
//
// Writes board.npy, side_to_move.npy, target.npy, result.npy, source.npy,
// phase.npy, zobrist.npy (the columns of training/nnue/packed.py) and
// game.npy (uint64 file offset of the first stem of each row's game, for the
// per-game split) into DIR, and prints a JSON summary on stdout. Diagnostics
// go to stderr. training/import_binpack.py drives this helper and publishes
// the packed dataset; see training/README.md.
//
// Every position in the selected chunks is decoded (the chains depend on
// the previous move); filters and sampling then choose the rows to write:
// early plies, side to move in check, capture moves, |score| above a cap,
// seeded sampling, then first-occurrence Zobrist dedupe.

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "binpack.hpp"
#include "chess/bitboard.hpp"

namespace {

using Clock = std::chrono::steady_clock;

struct Options {
    std::string input;
    std::string output_dir;
    std::uint64_t start_byte = 0;
    std::uint64_t end_byte = std::numeric_limits<std::uint64_t>::max();
    std::uint64_t max_positions = std::numeric_limits<std::uint64_t>::max();
    double sample_rate = 1.0;
    std::uint64_t seed = 0;
    unsigned min_ply = 16;
    int max_abs_score = 10000;
    bool keep_in_check = false;
    bool keep_capture_moves = false;
    double internal_per_pawn = 328.0;
    unsigned source = 5;
    std::vector<std::string> exclude_keys;
    std::string dump_path;
    std::uint64_t dump_limit = 0;
};

[[noreturn]] void usage_error(const std::string& message) {
    std::cerr << "binpack_convert: " << message << '\n';
    std::exit(2);
}

std::uint64_t parse_u64(const std::string& text, const char* name) {
    try {
        std::size_t used = 0;
        const auto value = std::stoull(text, &used, 10);
        if (used != text.size()) throw std::invalid_argument(text);
        return value;
    } catch (const std::exception&) {
        usage_error(std::string("invalid value for ") + name + ": " + text);
    }
}

double parse_double(const std::string& text, const char* name) {
    try {
        std::size_t used = 0;
        const auto value = std::stod(text, &used);
        if (used != text.size() || !std::isfinite(value)) {
            throw std::invalid_argument(text);
        }
        return value;
    } catch (const std::exception&) {
        usage_error(std::string("invalid value for ") + name + ": " + text);
    }
}

Options parse_options(int argc, char** argv) {
    Options options;
    for (int index = 1; index < argc; ++index) {
        const std::string flag = argv[index];
        auto value = [&]() -> std::string {
            if (index + 1 >= argc) usage_error(flag + " needs a value");
            return argv[++index];
        };
        if (flag == "--input") options.input = value();
        else if (flag == "--output-dir") options.output_dir = value();
        else if (flag == "--start-byte") options.start_byte = parse_u64(value(), "--start-byte");
        else if (flag == "--end-byte") options.end_byte = parse_u64(value(), "--end-byte");
        else if (flag == "--max-positions") options.max_positions = parse_u64(value(), "--max-positions");
        else if (flag == "--sample-rate") options.sample_rate = parse_double(value(), "--sample-rate");
        else if (flag == "--seed") options.seed = parse_u64(value(), "--seed");
        else if (flag == "--min-ply") options.min_ply = static_cast<unsigned>(parse_u64(value(), "--min-ply"));
        else if (flag == "--max-abs-score") options.max_abs_score = static_cast<int>(parse_u64(value(), "--max-abs-score"));
        else if (flag == "--keep-in-check") options.keep_in_check = true;
        else if (flag == "--keep-capture-moves") options.keep_capture_moves = true;
        else if (flag == "--internal-per-pawn") options.internal_per_pawn = parse_double(value(), "--internal-per-pawn");
        else if (flag == "--source") options.source = static_cast<unsigned>(parse_u64(value(), "--source"));
        else if (flag == "--exclude-keys") options.exclude_keys.push_back(value());
        else if (flag == "--dump") options.dump_path = value();
        else if (flag == "--dump-limit") options.dump_limit = parse_u64(value(), "--dump-limit");
        else usage_error("unknown option " + flag);
    }
    if (options.input.empty()) usage_error("--input is required");
    if (options.output_dir.empty() && options.dump_path.empty()) {
        usage_error("--output-dir or --dump is required");
    }
    if (!(options.sample_rate > 0.0 && options.sample_rate <= 1.0)) {
        usage_error("--sample-rate must be in (0, 1]");
    }
    if (!(options.internal_per_pawn > 0.0)) usage_error("--internal-per-pawn must be positive");
    if (options.source > 255U) usage_error("--source must fit in uint8");
    if (options.start_byte >= options.end_byte) usage_error("--start-byte must be below --end-byte");
    return options;
}

std::uint64_t splitmix64(std::uint64_t value) noexcept {
    value += 0x9E3779B97F4A7C15ULL;
    value = (value ^ (value >> 30U)) * 0xBF58476D1CE4E5B9ULL;
    value = (value ^ (value >> 27U)) * 0x94D049BB133111EBULL;
    return value ^ (value >> 31U);
}

// .npy writer (format 1.0) with a fixed 128-byte header so the row count
// can be patched in place when the file is finished.
class NpyWriter {
public:
    NpyWriter(const std::filesystem::path& path, std::string descr,
              std::string row_shape, std::size_t row_bytes)
        : path_(path), descr_(std::move(descr)), row_shape_(std::move(row_shape)),
          row_bytes_(row_bytes), file_(path, std::ios::binary | std::ios::trunc) {
        if (!file_) throw std::runtime_error("cannot write " + path.string());
        buffer_.reserve(1U << 20U);
        write_header(0);
    }

    void append(const void* data) {
        const auto* bytes = static_cast<const char*>(data);
        buffer_.insert(buffer_.end(), bytes, bytes + row_bytes_);
        if (buffer_.size() >= (1U << 20U)) flush();
        ++rows_;
    }

    void finish() {
        flush();
        file_.seekp(0);
        write_header(rows_);
        file_.close();
        if (!file_) throw std::runtime_error("failed writing " + path_.string());
    }

private:
    void flush() {
        file_.write(buffer_.data(), static_cast<std::streamsize>(buffer_.size()));
        buffer_.clear();
    }

    void write_header(std::uint64_t rows) {
        std::string dict = "{'descr': '" + descr_ +
                           "', 'fortran_order': False, 'shape': (" +
                           std::to_string(rows) + row_shape_ + "), }";
        constexpr std::size_t kTotal = 128;
        const std::size_t preamble = 10;
        if (preamble + dict.size() + 1 > kTotal) throw std::runtime_error("npy header too long");
        dict.append(kTotal - preamble - dict.size() - 1, ' ');
        dict.push_back('\n');
        const char magic[8] = {'\x93', 'N', 'U', 'M', 'P', 'Y', 1, 0};
        file_.write(magic, 8);
        const auto length = static_cast<std::uint16_t>(dict.size());
        const char length_bytes[2] = {static_cast<char>(length & 0xFFU),
                                      static_cast<char>(length >> 8U)};
        file_.write(length_bytes, 2);
        file_.write(dict.data(), static_cast<std::streamsize>(dict.size()));
    }

    std::filesystem::path path_;
    std::string descr_;
    std::string row_shape_;
    std::size_t row_bytes_;
    std::ofstream file_;
    std::vector<char> buffer_;
    std::uint64_t rows_ = 0;
};

// Open-addressing set of 64-bit keys (key 0 tracked separately), linear
// probing, load factor at most 3/4 (200M keys fit in 2 GiB).
class KeySet {
public:
    // Returns true when the key was newly inserted.
    bool insert(std::uint64_t key) {
        if (key == 0) {
            const bool fresh = !has_zero_;
            has_zero_ = true;
            return fresh;
        }
        if ((size_ + 1U) * 4U > slots_.size() * 3U) grow();
        const auto mask = slots_.size() - 1U;
        for (auto index = splitmix64(key) & mask;; index = (index + 1U) & mask) {
            if (slots_[index] == key) return false;
            if (slots_[index] == 0) {
                slots_[index] = key;
                ++size_;
                return true;
            }
        }
    }

    bool contains(std::uint64_t key) const {
        if (key == 0) return has_zero_;
        if (slots_.empty()) return false;
        const auto mask = slots_.size() - 1U;
        for (auto index = splitmix64(key) & mask;; index = (index + 1U) & mask) {
            if (slots_[index] == key) return true;
            if (slots_[index] == 0) return false;
        }
    }

    void reserve(std::uint64_t count) {
        while (slots_.size() * 3U < count * 4U) grow();
    }

private:
    void grow() {
        std::vector<std::uint64_t> old(std::max<std::size_t>(1024, slots_.size() * 2U), 0);
        old.swap(slots_);
        size_ = 0;
        const auto mask = slots_.size() - 1U;
        for (const auto key : old) {
            if (key == 0) continue;
            auto index = splitmix64(key) & mask;
            while (slots_[index] != 0) index = (index + 1U) & mask;
            slots_[index] = key;
            ++size_;
        }
    }

    std::vector<std::uint64_t> slots_;
    std::size_t size_ = 0;
    bool has_zero_ = false;
};

// Reads a 1-D little-endian uint64 .npy file (a packed zobrist column).
std::vector<std::uint64_t> read_u64_npy(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    char preamble[10];
    if (!file.read(preamble, 10) || std::memcmp(preamble, "\x93NUMPY", 6) != 0) {
        throw std::runtime_error(path + ": not a .npy file");
    }
    std::size_t header_length = 0;
    if (preamble[6] == 1) {
        header_length = static_cast<unsigned char>(preamble[8]) |
                        (static_cast<std::size_t>(static_cast<unsigned char>(preamble[9])) << 8U);
    } else {
        char extra[2];
        file.read(extra, 2);
        header_length = static_cast<unsigned char>(preamble[8]) |
                        (static_cast<std::size_t>(static_cast<unsigned char>(preamble[9])) << 8U) |
                        (static_cast<std::size_t>(static_cast<unsigned char>(extra[0])) << 16U) |
                        (static_cast<std::size_t>(static_cast<unsigned char>(extra[1])) << 24U);
    }
    std::string header(header_length, '\0');
    file.read(header.data(), static_cast<std::streamsize>(header_length));
    if (header.find("'<u8'") == std::string::npos ||
        header.find("'fortran_order': False") == std::string::npos) {
        throw std::runtime_error(path + ": expected a C-order <u8 array");
    }
    const auto start = file.tellg();
    file.seekg(0, std::ios::end);
    const auto bytes = static_cast<std::size_t>(file.tellg() - start);
    std::vector<std::uint64_t> keys(bytes / 8U);
    file.seekg(start);
    file.read(reinterpret_cast<char*>(keys.data()), static_cast<std::streamsize>(keys.size() * 8U));
    if (!file) throw std::runtime_error(path + ": truncated");
    static_assert(std::endian::native == std::endian::little);
    return keys;
}

std::string json_escape(const std::string& text) {
    std::string out;
    for (const char c : text) {
        if (c == '"' || c == '\\') { out += '\\'; out += c; }
        else if (static_cast<unsigned char>(c) < 0x20U) {
            char buffer[8];
            std::snprintf(buffer, sizeof buffer, "\\u%04x", c);
            out += buffer;
        } else out += c;
    }
    return out;
}

struct Columns {
    explicit Columns(const std::filesystem::path& dir)
        : board(dir / "board.npy", "|u1", ", 64", 64),
          side_to_move(dir / "side_to_move.npy", "|u1", ",", 1),
          target(dir / "target.npy", "<f4", ",", 4),
          result(dir / "result.npy", "|i1", ",", 1),
          source(dir / "source.npy", "|u1", ",", 1),
          phase(dir / "phase.npy", "|u1", ",", 1),
          zobrist(dir / "zobrist.npy", "<u8", ",", 8),
          game(dir / "game.npy", "<u8", ",", 8) {}

    void finish() {
        for (auto* writer : {&board, &side_to_move, &target, &result, &source,
                             &phase, &zobrist, &game}) {
            writer->finish();
        }
    }

    NpyWriter board, side_to_move, target, result, source, phase, zobrist, game;
};

struct Stats {
    std::uint64_t chunks = 0;
    std::uint64_t chunks_corrupt = 0;
    std::uint64_t chunks_truncated = 0;
    std::uint64_t truncated_bytes = 0;
    std::uint64_t trailing_bytes = 0;
    std::uint64_t chains = 0;
    std::uint64_t decoded = 0;
    std::uint64_t games = 0;
    std::uint64_t score_none = 0;
    std::map<std::string, std::uint64_t> dropped;
    std::uint64_t written = 0;
    std::array<std::uint64_t, 3> results{};  // written rows: loss, draw, win
    std::array<std::uint64_t, 3> phases{};
    std::uint64_t first_chunk_offset = 0;
    std::uint64_t end_offset = 0;
    bool stopped_at_max = false;
    unsigned min_stem_ply = 0xFFFF;
    unsigned max_ply = 0;
};

}  // namespace

int main(int argc, char** argv) {
    const auto options = parse_options(argc, argv);
    std::ifstream input(options.input, std::ios::binary);
    if (!input) {
        std::cerr << "binpack_convert: cannot open " << options.input << '\n';
        return 1;
    }
    input.seekg(0, std::ios::end);
    const auto file_size = static_cast<std::uint64_t>(input.tellg());
    input.seekg(0);

    std::unique_ptr<Columns> columns;
    if (!options.output_dir.empty()) {
        std::filesystem::create_directories(options.output_dir);
        columns = std::make_unique<Columns>(options.output_dir);
    }
    std::ofstream dump;
    if (!options.dump_path.empty()) {
        dump.open(options.dump_path, std::ios::trunc);
        if (!dump) {
            std::cerr << "binpack_convert: cannot write " << options.dump_path << '\n';
            return 1;
        }
    }

    KeySet seen;
    KeySet excluded;
    std::uint64_t excluded_count = 0;
    for (const auto& path : options.exclude_keys) {
        try {
            const auto keys = read_u64_npy(path);
            excluded.reserve(excluded_count + keys.size());
            for (const auto key : keys) excluded.insert(key);
            excluded_count += keys.size();
        } catch (const std::exception& error) {
            std::cerr << "binpack_convert: " << error.what() << '\n';
            return 1;
        }
    }
    if (options.max_positions != std::numeric_limits<std::uint64_t>::max()) {
        seen.reserve(std::min<std::uint64_t>(options.max_positions, 1ULL << 31U));
    }

    Stats stats;
    for (const char* reason : {"early_ply", "in_check", "capture_move", "score_cap",
                               "unsampled", "duplicate", "excluded_existing"}) {
        stats.dropped[reason] = 0;
    }
    const auto threshold = options.sample_rate >= 1.0
        ? std::numeric_limits<std::uint64_t>::max()
        : static_cast<std::uint64_t>(std::ldexp(options.sample_rate, 64));
    const auto seed_mix = splitmix64(options.seed ^ 0x62696E7061636BULL);
    const auto source = static_cast<std::uint8_t>(options.source);
    std::uint64_t dumped = 0;

    // Game tracking: a new game starts when the ply does not increase or
    // the result (from White's view) changes; the game id is the file
    // offset of its first stem.
    bool have_previous = false;
    unsigned previous_ply = 0;
    int previous_white_result = 0;
    std::uint64_t game_id = 0;

    auto visit = [&](const binpack::Entry& entry) -> bool {
        ++stats.decoded;
        const auto& position = entry.position;
        const bool white = position.side_to_move() == chess::Color::White;
        const int white_result = white ? entry.result : -entry.result;
        if (!have_previous || entry.ply <= previous_ply ||
            white_result != previous_white_result) {
            game_id = entry.chain_offset;
            ++stats.games;
        }
        have_previous = true;
        previous_ply = entry.ply;
        previous_white_result = white_result;
        if (entry.index_in_chain == 0) {
            stats.min_stem_ply = std::min<unsigned>(stats.min_stem_ply, entry.ply);
        }
        stats.max_ply = std::max<unsigned>(stats.max_ply, entry.ply);
        if (entry.score == 32002 || entry.score == -32002) ++stats.score_none;

        if (dump.is_open() && dumped < options.dump_limit) {
            dump << entry.chain_offset << '\t' << entry.index_in_chain << '\t'
                 << position.fen() << '\t' << binpack::move_to_uci(entry.move) << '\t'
                 << entry.score << '\t' << entry.ply << '\t'
                 << static_cast<int>(entry.result) << '\t' << position.key() << '\t'
                 << game_id << '\n';
            ++dumped;
        }
        if (!columns) {
            return dumped < options.dump_limit;
        }

        const char* reason = nullptr;
        if (entry.ply < options.min_ply) {
            reason = "early_ply";
        } else if (!options.keep_in_check && position.in_check(position.side_to_move())) {
            reason = "in_check";
        } else if (!options.keep_capture_moves && binpack::is_capture(position, entry.move)) {
            reason = "capture_move";
        } else if (std::abs(static_cast<int>(entry.score)) > options.max_abs_score) {
            reason = "score_cap";
        } else if (threshold != std::numeric_limits<std::uint64_t>::max() &&
                   splitmix64(seed_mix ^ splitmix64(entry.chain_offset * 0x10000ULL +
                                                    entry.index_in_chain)) >= threshold) {
            reason = "unsampled";
        } else if (excluded_count != 0 && excluded.contains(position.key())) {
            reason = "excluded_existing";
        } else if (!seen.insert(position.key())) {
            reason = "duplicate";
        }
        if (reason != nullptr) {
            ++stats.dropped[reason];
            return true;
        }

        std::array<std::uint8_t, 64> board{};
        for (chess::Square square = 0; square < 64U; ++square) {
            board[square] = static_cast<std::uint8_t>(position.piece_at(square));
        }
        const std::uint8_t side = white ? 1 : 0;
        const double centipawns = static_cast<double>(entry.score) * 100.0 /
                                  options.internal_per_pawn;
        const auto target = static_cast<float>(std::tanh(centipawns / 800.0));
        const auto result = entry.result;
        const auto non_pawn = std::popcount(
            position.occupancy() &
            ~(position.pieces(chess::Color::White, chess::PieceType::Pawn) |
              position.pieces(chess::Color::Black, chess::PieceType::Pawn) |
              position.pieces(chess::Color::White, chess::PieceType::King) |
              position.pieces(chess::Color::Black, chess::PieceType::King)));
        // training/nnue/sample_positions.py _phase: opening, middlegame, endgame.
        const std::uint8_t phase = non_pawn <= 4 ? 2 : (entry.ply < 16U ? 0 : 1);
        const auto key = position.key();
        columns->board.append(board.data());
        columns->side_to_move.append(&side);
        columns->target.append(&target);
        columns->result.append(&result);
        columns->source.append(&source);
        columns->phase.append(&phase);
        columns->zobrist.append(&key);
        columns->game.append(&game_id);
        ++stats.written;
        ++stats.results[static_cast<std::size_t>(result + 1)];
        ++stats.phases[phase];
        if (stats.written >= options.max_positions) {
            stats.stopped_at_max = true;
            return false;
        }
        return true;
    };

    const auto started = Clock::now();
    std::vector<std::uint8_t> payload;
    std::uint64_t offset = 0;
    bool first_selected = true;
    while (offset < file_size && offset < options.end_byte) {
        std::array<std::uint8_t, binpack::kChunkHeaderSize> header{};
        if (file_size - offset < header.size()) {
            ++stats.chunks_truncated;
            stats.truncated_bytes += file_size - offset;
            std::cerr << "binpack_convert: skipping truncated chunk header at byte "
                      << offset << " (" << file_size - offset << " bytes)\n";
            break;
        }
        input.seekg(static_cast<std::streamoff>(offset));
        input.read(reinterpret_cast<char*>(header.data()), header.size());
        if (!input || std::memcmp(header.data(), "BINP", 4) != 0) {
            std::cerr << "binpack_convert: missing BINP magic at byte " << offset << '\n';
            return 1;
        }
        const std::uint32_t size = header[4] | (static_cast<std::uint32_t>(header[5]) << 8U) |
                                   (static_cast<std::uint32_t>(header[6]) << 16U) |
                                   (static_cast<std::uint32_t>(header[7]) << 24U);
        if (size > binpack::kMaxChunkSize) {
            std::cerr << "binpack_convert: chunk at byte " << offset << " claims "
                      << size << " bytes; malformed file\n";
            return 1;
        }
        const auto payload_offset = offset + header.size();
        const auto next = payload_offset + size;
        if (offset < options.start_byte) {
            offset = next;
            continue;
        }
        if (next > file_size) {
            ++stats.chunks_truncated;
            stats.truncated_bytes += file_size - offset;
            std::cerr << "binpack_convert: skipping truncated final chunk at byte "
                      << offset << " (" << file_size - payload_offset << " of " << size
                      << " payload bytes present)\n";
            break;
        }
        if (first_selected) {
            stats.first_chunk_offset = offset;
            first_selected = false;
        }
        payload.resize(size);
        input.read(reinterpret_cast<char*>(payload.data()), size);
        if (!input) {
            std::cerr << "binpack_convert: read error at byte " << payload_offset << '\n';
            return 1;
        }
        ++stats.chunks;
        try {
            const auto chunk = binpack::decode_chunk(payload.data(), payload.size(),
                                                     payload_offset, visit);
            stats.chains += chunk.chains;
            stats.trailing_bytes += chunk.trailing_bytes;
            if (chunk.stopped) {
                stats.end_offset = next;
                break;
            }
        } catch (const binpack::DecodeError& error) {
            ++stats.chunks_corrupt;
            have_previous = false;
            std::cerr << "binpack_convert: skipping rest of corrupt chunk at byte "
                      << offset << ": " << error.what() << '\n';
        }
        offset = next;
        stats.end_offset = offset;
    }
    if (columns) columns->finish();
    const double elapsed =
        std::chrono::duration<double>(Clock::now() - started).count();

    std::ostringstream json;
    json << "{\n";
    json << "  \"input\": \"" << json_escape(options.input) << "\",\n";
    json << "  \"input_size\": " << file_size << ",\n";
    json << "  \"byte_range\": [" << stats.first_chunk_offset << ", " << stats.end_offset << "],\n";
    json << "  \"chunks\": " << stats.chunks << ",\n";
    json << "  \"chunks_corrupt\": " << stats.chunks_corrupt << ",\n";
    json << "  \"chunks_truncated\": " << stats.chunks_truncated << ",\n";
    json << "  \"truncated_bytes\": " << stats.truncated_bytes << ",\n";
    json << "  \"trailing_bytes\": " << stats.trailing_bytes << ",\n";
    json << "  \"chains\": " << stats.chains << ",\n";
    json << "  \"games\": " << stats.games << ",\n";
    json << "  \"decoded\": " << stats.decoded << ",\n";
    json << "  \"score_none\": " << stats.score_none << ",\n";
    json << "  \"min_stem_ply\": " << (stats.chains ? stats.min_stem_ply : 0) << ",\n";
    json << "  \"max_ply\": " << stats.max_ply << ",\n";
    json << "  \"excluded_keys_loaded\": " << excluded_count << ",\n";
    json << "  \"dropped\": {";
    bool first = true;
    for (const auto& [reason, count] : stats.dropped) {
        json << (first ? "" : ", ") << '"' << reason << "\": " << count;
        first = false;
    }
    json << "},\n";
    json << "  \"written\": " << stats.written << ",\n";
    json << "  \"written_results\": {\"-1\": " << stats.results[0] << ", \"0\": "
         << stats.results[1] << ", \"1\": " << stats.results[2] << "},\n";
    json << "  \"written_phases\": {\"opening\": " << stats.phases[0]
         << ", \"middlegame\": " << stats.phases[1] << ", \"endgame\": "
         << stats.phases[2] << "},\n";
    json << "  \"stopped_at_max_positions\": " << (stats.stopped_at_max ? "true" : "false") << ",\n";
    json << "  \"elapsed_seconds\": " << elapsed << ",\n";
    json << "  \"decoded_per_second\": "
         << (elapsed > 0.0 ? static_cast<double>(stats.decoded) / elapsed : 0.0) << "\n";
    json << "}\n";
    std::cout << json.str();
    return 0;
}
