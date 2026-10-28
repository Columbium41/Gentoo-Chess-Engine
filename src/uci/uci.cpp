#include "uci/uci.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <ios>
#include <istream>
#include <memory>
#include <mutex>
#include <ostream>
#include <string>
#include <string_view>
#include <variant>

#include "chess/fen.hpp"
#include "chess/build_info.hpp"
#include "chess/movegen.hpp"
#include "nnue/weight_file.hpp"
#include "search/search.hpp"
#include "search/search_params.hpp"

namespace uci {

namespace {

void write_identification(std::ostream& protocol,
                          std::string_view default_nnue_file) {
    protocol << "id name chess-engine\n"
             << "id author chess-engine\n"
             << "option name Hash type spin default 16 min 1 max 1024\n"
             << "option name Threads type spin default 1 min 1 max "
             << search::kMaxSearchThreads << '\n'
             << "option name NNUEFile type string default "
             << (default_nnue_file.empty() ? "<empty>" : default_nnue_file)
             << '\n'
             << "option name OwnBook type check default false\n"
             << "option name BookFile type string default <empty>\n";
    if constexpr (search::params::kTunable) {
        // SPSA tuning build: every search parameter is a spin option.
        for (const auto& spec : search::params::kSpecs) {
            protocol << "option name " << spec.name << " type spin default "
                     << spec.value << " min " << spec.min << " max "
                     << spec.max << '\n';
        }
    }
    protocol << "uciok\n" << std::flush;
}

struct Tokens {
    std::array<std::string_view, 512> values{};
    std::size_t count = 0;
    bool overflow = false;

    bool empty() const noexcept { return count == 0; }
    std::size_t size() const noexcept { return count; }

    const std::string_view& operator[](std::size_t index) const {
        return values[index];
    }
};

bool is_uci_space(char character) noexcept {
    return std::isspace(static_cast<unsigned char>(character)) != 0;
}

class TokenReader {
public:
    explicit TokenReader(std::string_view input) : input_(input) {}

    bool next(std::string_view& token) {
        while (cursor_ < input_.size() && is_uci_space(input_[cursor_])) {
            ++cursor_;
        }
        if (cursor_ == input_.size()) {
            return false;
        }
        const auto begin = cursor_;
        while (cursor_ < input_.size() && !is_uci_space(input_[cursor_])) {
            ++cursor_;
        }
        token = input_.substr(begin, cursor_ - begin);
        return true;
    }

private:
    std::string_view input_;
    std::size_t cursor_ = 0;
};

Tokens split(std::string_view input) {
    Tokens tokens;
    TokenReader reader(input);
    std::string_view token;
    while (reader.next(token)) {
        if (tokens.count == tokens.values.size()) {
            tokens.overflow = true;
            return tokens;
        }
        tokens.values[tokens.count++] = token;
    }
    return tokens;
}

template <typename Integer>
bool parse_integer(std::string_view token, Integer& value) {
    const auto* begin = token.data();
    const auto* end = begin + token.size();
    const auto [parsed_end, error] = std::from_chars(begin, end, value);
    return error == std::errc{} && parsed_end == end;
}

bool parse_square(std::string_view token, chess::Square& square) {
    if (token.size() != 2 || token[0] < 'a' || token[0] > 'h' ||
        token[1] < '1' || token[1] > '8') {
        return false;
    }
    square = chess::make_square(static_cast<std::uint8_t>(token[0] - 'a'),
                                static_cast<std::uint8_t>(token[1] - '1'));
    return true;
}

bool parse_promotion(char token, chess::PieceType& promotion) {
    switch (token) {
        case 'q':
            promotion = chess::PieceType::Queen;
            return true;
        case 'r':
            promotion = chess::PieceType::Rook;
            return true;
        case 'b':
            promotion = chess::PieceType::Bishop;
            return true;
        case 'n':
            promotion = chess::PieceType::Knight;
            return true;
        default:
            return false;
    }
}

bool parse_move(const chess::Position& position, std::string_view token,
                chess::Move& move) {
    if (token.size() != 4 && token.size() != 5) {
        return false;
    }

    chess::Square from = 0;
    chess::Square to = 0;
    if (!parse_square(token.substr(0, 2), from) ||
        !parse_square(token.substr(2, 2), to)) {
        return false;
    }

    auto promotion = chess::PieceType::None;
    if (token.size() == 5 && !parse_promotion(token[4], promotion)) {
        return false;
    }

    const auto moves = chess::generate_legal_moves(position);
    for (std::uint16_t index = 0; index < moves.size; ++index) {
        const auto candidate = moves.moves[index];
        if (candidate.from == from && candidate.to == to &&
            candidate.promotion == promotion) {
            move = candidate;
            return true;
        }
    }
    return false;
}

void write_move(std::ostream& protocol, chess::Move move) {
    protocol.put(static_cast<char>('a' + chess::file_of(move.from)));
    protocol.put(static_cast<char>('1' + chess::rank_of(move.from)));
    protocol.put(static_cast<char>('a' + chess::file_of(move.to)));
    protocol.put(static_cast<char>('1' + chess::rank_of(move.to)));
    switch (move.promotion) {
        case chess::PieceType::Queen:
            protocol.put('q');
            break;
        case chess::PieceType::Rook:
            protocol.put('r');
            break;
        case chess::PieceType::Bishop:
            protocol.put('b');
            break;
        case chess::PieceType::Knight:
            protocol.put('n');
            break;
        default:
            break;
    }
}

bool apply_position(std::string_view command, chess::Position& position,
                    std::string& error) {
    TokenReader reader(command);
    std::string_view token;
    if (!reader.next(token) || token != "position") {
        error = "expected position command";
        return false;
    }
    if (!reader.next(token)) {
        error = "missing position source";
        return false;
    }

    chess::Position candidate;
    if (token == "startpos") {
        candidate = chess::Position::startpos();
    } else if (token == "fen") {
        std::string fen;
        fen.reserve(128);
        for (int field = 0; field < 6; ++field) {
            if (!reader.next(token)) {
                error = "FEN must contain six fields";
                return false;
            }
            if (field != 0) {
                fen += ' ';
            }
            fen += token;
        }
        const auto parsed = chess::parse_fen(fen);
        if (const auto* fen_error = std::get_if<chess::FenError>(&parsed)) {
            error = fen_error->message;
            return false;
        }
        candidate = std::get<chess::Position>(parsed);
    } else {
        error = "expected startpos or fen";
        return false;
    }

    if (!reader.next(token)) {
        position = std::move(candidate);
        return true;
    }
    if (token != "moves") {
        error = "expected moves";
        return false;
    }
    if (!reader.next(token)) {
        error = "missing move list";
        return false;
    }

    do {
        chess::Move move;
        if (!parse_move(candidate, token, move)) {
            error = "illegal move " + std::string(token);
            return false;
        }
        chess::StateInfo state;
        chess::make_move(candidate, move, state);
    } while (reader.next(token));
    position = std::move(candidate);
    return true;
}

bool apply_option(const Tokens& tokens, Options& options, std::string& error) {
    if (tokens.size() < 4 || tokens[1] != "name") {
        error = "expected name and value";
        return false;
    }

    std::size_t value_index = 2;
    while (value_index < tokens.size() && tokens[value_index] != "value") {
        ++value_index;
    }
    if (value_index != 3 || value_index == tokens.size()) {
        error = "expected name and value";
        return false;
    }
    const auto& name = tokens[2];
    if (name == "NNUEFile" || name == "BookFile") {
        auto& file = name == "NNUEFile" ? options.nnue_file : options.book_file;
        if (value_index + 1 == tokens.size()) {
            file.clear();
        } else {
            const auto* begin = tokens[value_index + 1].data();
            const auto last = tokens[tokens.size() - 1];
            file.assign(begin, last.data() + last.size());
        }
        return true;
    }
    if (value_index + 2 != tokens.size()) {
        error = "expected one value";
        return false;
    }

    const auto& value = tokens[value_index + 1];
    if (name == "OwnBook") {
        if (value == "true") {
            options.own_book = true;
            return true;
        }
        if (value == "false") {
            options.own_book = false;
            return true;
        }
        error = "value is not a boolean";
        return false;
    }
    int parsed = 0;
    if (!parse_integer(value, parsed)) {
        error = "value is not an integer";
        return false;
    }
    if (name == "Hash" && value_index == 3 && parsed >= 1 &&
        parsed <= 1024) {
        options.hash = parsed;
        return true;
    }
    if (name == "Threads" && value_index == 3 && parsed >= 1 &&
        static_cast<std::size_t>(parsed) <= search::kMaxSearchThreads) {
        options.threads = parsed;
        return true;
    }
    // Tuning build: a search parameter, applied at the next go.
    if (search::params::set_pending(name, parsed)) {
        return true;
    }
    error = "unknown option or value out of range";
    return false;
}

// Returns {soft, hard} milliseconds for one move from the side's clock.
std::pair<std::chrono::milliseconds, std::chrono::milliseconds>
allocate_clock_time(std::int64_t clock, std::int64_t increment,
                    std::int64_t movestogo) {
    constexpr std::int64_t overhead = 30;
    const std::int64_t available = std::max<std::int64_t>(1, clock - overhead);
    const std::int64_t mtg =
        movestogo > 0 ? std::min<std::int64_t>(movestogo, 50) : 25;
    std::int64_t soft = available / mtg + increment * 3 / 4;
    std::int64_t hard = movestogo == 1 ? available - available / 10
                                       : std::min(available / 2, soft * 4);
    hard = std::clamp<std::int64_t>(hard, 1, available);
    soft = std::clamp<std::int64_t>(soft, 1, hard);
    return {std::chrono::milliseconds(soft), std::chrono::milliseconds(hard)};
}

bool parse_go_tokens(const Tokens& tokens, chess::Color side,
                     search::SearchLimits& limits, std::string& error) {
    if (tokens.empty() || tokens[0] != "go" || tokens.overflow) {
        error = "expected go command";
        return false;
    }

    constexpr std::array<std::string_view, 6> time_names{
        "movetime", "wtime", "btime", "winc", "binc", "movestogo"};
    std::array<std::optional<std::int64_t>, 6> times{};
    // Leave headroom for duration conversion, clock addition and increments.
    constexpr auto max_time = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::duration::max() / 4).count();

    for (std::size_t index = 1; index < tokens.size();) {
        if (tokens[index] == "infinite") {
            if (limits.infinite) {
                error = "duplicate infinite";
                return false;
            }
            limits.infinite = true;
            ++index;
            continue;
        } else if (tokens[index] == "depth") {
            int depth = 0;
            if (index + 1 >= tokens.size() || limits.depth ||
                !parse_integer(tokens[index + 1], depth) || depth < 1) {
                error = "invalid depth";
                return false;
            }
            limits.depth = depth;
        } else if (tokens[index] == "nodes") {
            std::uint64_t nodes = 0;
            if (index + 1 >= tokens.size() || limits.nodes ||
                !parse_integer(tokens[index + 1], nodes) || nodes == 0) {
                error = "invalid nodes";
                return false;
            }
            limits.nodes = nodes;
        } else {
            const auto found = std::find(time_names.begin(), time_names.end(),
                                         tokens[index]);
            if (found == time_names.end()) {
                error = "unsupported limit " + std::string(tokens[index]);
                return false;
            }
            const auto field = static_cast<std::size_t>(found - time_names.begin());
            std::int64_t value = 0;
            if (index + 1 >= tokens.size() || times[field] ||
                !parse_integer(tokens[index + 1], value) || value < 0 ||
                ((field == 0 || field == 5) && value == 0) ||
                (field != 5 && value > max_time)) {
                error = "invalid " + std::string(tokens[index]);
                return false;
            }
            times[field] = value;
        }
        index += 2;
    }
    if (times[0]) {
        limits.move_time = std::chrono::milliseconds(*times[0]);
    } else {
        const auto clock = times[side == chess::Color::White ? 1 : 2];
        const auto increment =
            times[side == chess::Color::White ? 3 : 4].value_or(0);
        if (clock) {
            const auto allocation = allocate_clock_time(
                *clock, increment, times[5].value_or(0));
            limits.soft_time = allocation.first;
            limits.move_time = allocation.second;
        }
    }
    if (!limits.depth && !limits.nodes && !limits.infinite && !limits.move_time) {
        error = "expected a search limit or side-to-move clock";
        return false;
    }
    return true;
}

void report_search(const search::SearchResult& result, bool terminal,
                   std::ostream& protocol) {
    if (result.depth > 0 && !result.principal_variation.empty()) {
        protocol << "info depth " << result.depth << " seldepth "
                 << result.max_ply << " score ";
        constexpr auto mate_threshold = eval::kMateScore - 1000;
        if (result.score >= mate_threshold) {
            protocol << "mate "
                     << (eval::kMateScore - result.score + 1) / 2;
        } else if (result.score <= -mate_threshold) {
            protocol << "mate -"
                     << (eval::kMateScore + result.score + 1) / 2;
        } else {
            protocol << "cp " << result.score;
        }
        protocol << " nodes " << result.nodes << " pv";
        for (const auto move : result.principal_variation) {
            protocol.put(' ');
            write_move(protocol, move);
        }
        protocol << '\n';
    }
    protocol << "bestmove ";
    if (terminal) {
        protocol << "0000";
    } else {
        write_move(protocol, result.best_move);
    }
    protocol << '\n' << std::flush;
}

// Machine-readable evaluator status. A failed NNUE session reports backend
// classical_fallback; harnesses must treat any such record as contaminated.
void write_evaluator_status(const eval::Evaluator& evaluator,
                            std::ostream& protocol) {
    protocol << "info string evaluator_status backend "
             << evaluator.active_backend() << " fallback_evals "
             << evaluator.fallback_count() << '\n';
}

std::string sanitized(std::string text) {
    for (auto& character : text) {
        if (std::iscntrl(static_cast<unsigned char>(character)) != 0) {
            character = ' ';
        }
    }
    return text;
}

void report_book_move(chess::Move move, std::ostream& protocol) {
    protocol << "bestmove ";
    write_move(protocol, move);
    protocol << '\n' << std::flush;
}

}  // namespace

bool parse_go(std::string_view command, chess::Color side,
              search::SearchLimits& limits, std::string& error) {
    search::SearchLimits candidate;
    if (!parse_go_tokens(split(command), side, candidate, error)) {
        return false;
    }
    limits = candidate;
    return true;
}

bool UciController::load_nnue(const std::string& file, std::string& error) {
    try {
        auto network = std::make_shared<const nnue::NnueNetwork>(
            nnue::WeightFile::load_network(file));
        evaluator_.set_nnue(std::move(network));
    } catch (const std::exception& exception) {
        error = exception.what();
        return false;
    }
    fallback_diagnosed_ = false;
    std::error_code path_error;
    auto active_path = std::filesystem::absolute(file, path_error);
    active_nnue_file_ =
        (path_error ? std::filesystem::path(file) : active_path).lexically_normal();
    return true;
}

int UciController::run(std::istream& input, std::ostream& protocol,
                       std::ostream& diagnostics) {
    auto position = chess::Position::startpos();
    std::mutex protocol_mutex;
    const auto diagnose_fallback = [&] {
        if (!evaluator_.nnue_failed() || fallback_diagnosed_) {
            return;
        }
        fallback_diagnosed_ = true;
        diagnostics << "nnue failure: evaluator fell back to classical for "
                    << active_nnue_file_.string() << ": "
                    << sanitized(evaluator_.failure_reason()) << '\n'
                    << std::flush;
    };
    search::SearchController search_controller([&](const search::SearchResult& result) {
        const std::lock_guard lock(protocol_mutex);
        if (evaluator_.nnue_failed()) {
            diagnose_fallback();
            write_evaluator_status(evaluator_, protocol);
        }
        report_search(result, result.best_move.from == result.best_move.to, protocol);
    });
    search_controller.set_evaluator(&evaluator_);
    // Options persist across run() calls; each run has its own controller.
    if (options_.threads != 1) {
        search_controller.set_threads(static_cast<std::size_t>(options_.threads));
    }
    const auto stop_search = [&] {
        search_controller.request_stop();
        search_controller.wait();
    };
    const auto diagnose = [&](std::string_view kind, std::string_view error) {
        // A diagnostic stream (notably cerr) may flush its tied protocol stream.
        const std::lock_guard lock(protocol_mutex);
        diagnostics << "invalid " << kind << ": " << error << '\n';
    };
    // The startup network is tried once per controller, on the first run, and
    // becomes the advertised default only if it loads.
    if (!default_nnue_file_.empty()) {
        const auto file = std::exchange(default_nnue_file_, {}).string();
        std::string error;
        if (load_nnue(file, error)) {
            options_.nnue_file = file;
            default_nnue_option_ = file;
            search_controller.new_game();
        } else {
            diagnostics << "nnue default unavailable: " << sanitized(file)
                        << ": " << sanitized(error) << "; using classical\n"
                        << std::flush;
        }
    }
    std::string line;
    while (std::getline(input, line)) {
        const auto tokens = split(line);
        if (tokens.empty()) {
            continue;
        }
        if (tokens[0] == "position") {
            stop_search();
            std::string error;
            if (!apply_position(line, position, error)) {
                diagnose("position", error);
            }
            continue;
        }
        if (tokens.overflow) {
            diagnose("command", "too many tokens");
            continue;
        }

        if (tokens[0] == "uci" && tokens.size() == 1) {
            const std::lock_guard lock(protocol_mutex);
            write_identification(protocol, default_nnue_option_);
        } else if (tokens[0] == "isready" && tokens.size() == 1) {
            const std::lock_guard lock(protocol_mutex);
            protocol << "info string build type " << chess::build_info::type
                     << " identity " << chess::build_info::identity << '\n';
            write_evaluator_status(evaluator_, protocol);
            if (evaluator_.nnue_failed()) {
                diagnose_fallback();
                protocol << "info string evaluator classical_fallback file "
                         << active_nnue_file_.string() << '\n';
            } else if (evaluator_.uses_nnue()) {
                protocol << "info string evaluator nnue file "
                         << active_nnue_file_.string() << '\n';
            } else {
                protocol << "info string evaluator classical\n";
            }
            protocol << "readyok\n" << std::flush;
        } else if (tokens[0] == "eval" && tokens.size() == 1) {
            stop_search();
            const auto score = evaluator_.evaluate_runtime_units(position);
            const std::lock_guard lock(protocol_mutex);
            const bool nnue_score =
                evaluator_.uses_nnue() && !evaluator_.nnue_failed();
            if (evaluator_.nnue_failed()) {
                diagnose_fallback();
                write_evaluator_status(evaluator_, protocol);
            }
            protocol << "info string eval raw_score " << score << " units "
                     << (nnue_score ? "integer_runtime_score"
                                    : "classical_centipawns")
                     << " contract "
                     << (nnue_score ? "nnue-v1"
                         : evaluator_.uses_nnue() ? "classical-fallback-v1"
                                                  : "classical-v1")
                     << '\n' << std::flush;
        } else if (tokens[0] == "setoption") {
            stop_search();
            const auto previous_hash = options_.hash;
            const auto previous_threads = options_.threads;
            Options candidate = options_;
            std::string error;
            if (!apply_option(tokens, candidate, error)) {
                diagnose("option", error);
                continue;
            }

            const bool changing_book_file =
                tokens.size() >= 3 && tokens[1] == "name" &&
                tokens[2] == "BookFile";
            const bool changing_nnue_file =
                tokens.size() >= 3 && tokens[1] == "name" &&
                tokens[2] == "NNUEFile";
            if (changing_book_file && candidate.book_file.empty()) {
                opening_book_.clear();
            } else if (changing_book_file) {
                book::OpeningBook candidate_book;
                if (!candidate_book.load(candidate.book_file, error)) {
                    diagnose("option", error);
                    continue;
                }
                opening_book_ = std::move(candidate_book);
            }
            if (changing_nnue_file) {
                if (candidate.nnue_file.empty()) {
                    evaluator_.clear_nnue();
                    fallback_diagnosed_ = false;
                    active_nnue_file_.clear();
                } else if (!load_nnue(candidate.nnue_file, error)) {
                    diagnose("option", error);
                    continue;
                }
                search_controller.new_game();
            }
            options_ = std::move(candidate);
            if (options_.hash != previous_hash) {
                search_controller.set_hash_size(
                    static_cast<std::size_t>(options_.hash));
            }
            if (options_.threads != previous_threads) {
                search_controller.set_threads(
                    static_cast<std::size_t>(options_.threads));
            }
        } else if (tokens[0] == "tuneparams" && tokens.size() == 1) {
            // Non-standard: the search parameters as one JSON line (for
            // training.spsa). Values are those the next search will use.
            stop_search();
            search::params::apply_pending();
            const std::lock_guard lock(protocol_mutex);
            protocol << search::params::to_json() << '\n' << std::flush;
        } else if (tokens[0] == "ucinewgame" && tokens.size() == 1) {
            stop_search();
            search_controller.new_game();
            position = chess::Position::startpos();
        } else if (tokens[0] == "go") {
            search::SearchLimits limits;
            std::string error;
            if (!parse_go(line, position.side_to_move(), limits, error)) {
                diagnose("go", error);
                continue;
            }
            stop_search();
            if (options_.own_book) {
                if (const auto move = opening_book_.choose(position)) {
                    const std::lock_guard lock(protocol_mutex);
                    report_book_move(*move, protocol);
                    continue;
                }
            }
            // Parameter changes take effect here, while no search runs.
            search::params::apply_pending();
            search_controller.start(position, limits);
        } else if (tokens[0] == "stop" && tokens.size() == 1) {
            stop_search();
        } else if (tokens[0] == "quit" && tokens.size() == 1) {
            break;
        } else {
            diagnose("command", line);
        }
    }
    stop_search();
    return 0;
}

}  // namespace uci
