#include "book/opening_book.hpp"

#include <algorithm>
#include <charconv>
#include <cctype>
#include <fstream>
#include <string_view>
#include <utility>

#include "chess/fen.hpp"
#include "chess/movegen.hpp"

namespace book {

namespace {

constexpr std::string_view kHeader = "# chess-engine-book-v1";

std::string_view trim(std::string_view text) {
    while (!text.empty() &&
           std::isspace(static_cast<unsigned char>(text.front())) != 0) {
        text.remove_prefix(1);
    }
    while (!text.empty() &&
           std::isspace(static_cast<unsigned char>(text.back())) != 0) {
        text.remove_suffix(1);
    }
    return text;
}

std::optional<chess::Square> parse_square(std::string_view text) {
    if (text.size() != 2U || text[0] < 'a' || text[0] > 'h' ||
        text[1] < '1' || text[1] > '8') {
        return std::nullopt;
    }
    return chess::make_square(static_cast<std::uint8_t>(text[0] - 'a'),
                              static_cast<std::uint8_t>(text[1] - '1'));
}

std::optional<chess::PieceType> parse_promotion(char symbol) {
    switch (symbol) {
    case 'q': return chess::PieceType::Queen;
    case 'r': return chess::PieceType::Rook;
    case 'b': return chess::PieceType::Bishop;
    case 'n': return chess::PieceType::Knight;
    default: return std::nullopt;
    }
}

std::optional<chess::Move> parse_uci_move(std::string_view text) {
    if (text.size() != 4U && text.size() != 5U) {
        return std::nullopt;
    }
    const auto from = parse_square(text.substr(0, 2));
    const auto to = parse_square(text.substr(2, 2));
    if (!from || !to) {
        return std::nullopt;
    }

    chess::Move move;
    move.from = *from;
    move.to = *to;
    if (text.size() == 5U) {
        const auto promotion = parse_promotion(text[4]);
        if (!promotion) {
            return std::nullopt;
        }
        move.promotion = *promotion;
    }
    return move;
}

std::optional<std::uint16_t> parse_weight(std::string_view text) {
    std::uint16_t weight = 0;
    const auto result = std::from_chars(text.data(), text.data() + text.size(),
                                        weight);
    if (text.empty() || result.ec != std::errc{} ||
        result.ptr != text.data() + text.size() || weight == 0U) {
        return std::nullopt;
    }
    return weight;
}

std::optional<std::string> normalized_fen(std::string_view four_fields) {
    std::string full_fen{four_fields};
    full_fen += " 0 1";
    const auto parsed = chess::parse_fen(full_fen);
    if (!std::holds_alternative<chess::Position>(parsed)) {
        return std::nullopt;
    }

    const auto fen = std::get<chess::Position>(parsed).fen();
    const auto final_space = fen.rfind(' ');
    if (final_space == std::string::npos || final_space == 0U) {
        return std::nullopt;
    }
    const auto penultimate_space = fen.rfind(' ', final_space - 1U);
    if (penultimate_space == std::string::npos) {
        return std::nullopt;
    }
    return fen.substr(0, penultimate_space);
}

std::string normalized_fen(const chess::Position& position) {
    const auto fen = position.fen();
    const auto final_space = fen.rfind(' ');
    const auto penultimate_space = fen.rfind(' ', final_space - 1U);
    return fen.substr(0, penultimate_space);
}

bool same_move(const chess::Move& lhs, const chess::Move& rhs) {
    return lhs.from == rhs.from && lhs.to == rhs.to &&
           lhs.promotion == rhs.promotion;
}

}  // namespace

bool OpeningBook::load(const std::filesystem::path& path, std::string& error) {
    std::ifstream input(path);
    if (!input) {
        error = "unable to open opening book";
        return false;
    }

    std::string line;
    if (!std::getline(input, line) || line != kHeader) {
        error = "opening book has an invalid version header";
        return false;
    }

    std::vector<Record> candidate;
    std::size_t source_order = 0;
    std::size_t line_number = 1;
    while (std::getline(input, line)) {
        ++line_number;
        const std::string_view text{line};
        const auto trimmed_text = trim(text);
        if (trimmed_text.empty() || trimmed_text.front() == '#') {
            continue;
        }

        const auto first_separator = text.find(';');
        const auto second_separator =
            first_separator == std::string_view::npos
                ? std::string_view::npos
                : text.find(';', first_separator + 1U);
        if (first_separator == std::string_view::npos ||
            second_separator == std::string_view::npos ||
            text.find(';', second_separator + 1U) != std::string_view::npos) {
            error = "invalid opening book record on line " +
                    std::to_string(line_number);
            return false;
        }

        const auto fen = normalized_fen(trim(text.substr(0, first_separator)));
        const auto move = parse_uci_move(
            trim(text.substr(first_separator + 1U,
                             second_separator - first_separator - 1U)));
        const auto weight = parse_weight(trim(text.substr(second_separator + 1U)));
        if (!fen || !move || !weight) {
            error = "invalid opening book record on line " +
                    std::to_string(line_number);
            return false;
        }

        candidate.push_back(Record{*fen, *move, *weight, source_order});
        ++source_order;
    }
    if (input.bad()) {
        error = "failed while reading opening book";
        return false;
    }

    std::sort(candidate.begin(), candidate.end(),
              [](const Record& lhs, const Record& rhs) {
                  if (lhs.fen != rhs.fen) {
                      return lhs.fen < rhs.fen;
                  }
                  return lhs.source_order < rhs.source_order;
    });
    records_ = std::move(candidate);
    loaded_ = true;
    error.clear();
    return true;
}

void OpeningBook::clear() noexcept {
    records_.clear();
    loaded_ = false;
}

bool OpeningBook::loaded() const noexcept {
    return loaded_;
}

std::optional<chess::Move> OpeningBook::choose(
    const chess::Position& position) const {
    const auto fen = normalized_fen(position);

    const auto first = std::lower_bound(
        records_.begin(), records_.end(), fen,
        [](const Record& record, const std::string& key) {
            return record.fen < key;
        });
    if (first == records_.end() || first->fen != fen) {
        return std::nullopt;
    }

    const auto legal_moves = chess::generate_legal_moves(position);
    const Record* best = nullptr;
    chess::Move best_move;
    for (auto record = first;
         record != records_.end() && record->fen == fen; ++record) {
        const chess::Move* legal_move = nullptr;
        for (std::uint16_t index = 0; index < legal_moves.size; ++index) {
            if (same_move(record->move, legal_moves.moves[index])) {
                legal_move = &legal_moves.moves[index];
                break;
            }
        }
        if (legal_move != nullptr &&
            (best == nullptr || record->weight > best->weight ||
             (record->weight == best->weight &&
              record->source_order < best->source_order))) {
            best = &*record;
            best_move = *legal_move;
        }
    }
    if (best == nullptr) {
        return std::nullopt;
    }
    return best_move;
}

}  // namespace book
