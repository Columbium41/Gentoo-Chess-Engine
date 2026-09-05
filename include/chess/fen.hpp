#pragma once

#include <string>
#include <string_view>
#include <variant>

#include "chess/position.hpp"

namespace chess {

struct FenError {
    std::string message;
};

std::variant<Position, FenError> parse_fen(std::string_view fen);

}  // namespace chess
