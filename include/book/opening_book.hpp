#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include "chess/move.hpp"
#include "chess/position.hpp"

namespace book {

class OpeningBook {
public:
    bool load(const std::filesystem::path& path, std::string& error);
    void clear() noexcept;
    bool loaded() const noexcept;
    std::optional<chess::Move> choose(const chess::Position& position) const;

private:
    struct Record {
        std::string fen;
        chess::Move move;
        std::uint16_t weight = 0;
        std::size_t source_order = 0;
    };

    std::vector<Record> records_;
    bool loaded_ = false;
};

}  // namespace book
