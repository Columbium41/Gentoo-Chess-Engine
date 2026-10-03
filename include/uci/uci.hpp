#pragma once

#include <filesystem>
#include <iosfwd>
#include <string>
#include <string_view>

#include "book/opening_book.hpp"
#include "chess/types.hpp"
#include "eval/evaluator.hpp"
#include "search/search_limits.hpp"

namespace uci {

struct Options {
    int hash = 16;
    int threads = 1;
    std::string nnue_file;
    bool own_book = false;
    std::string book_file;
};

// Parse a complete go command. Invalid input leaves limits unchanged.
bool parse_go(std::string_view command, chess::Color side,
              search::SearchLimits& limits, std::string& error);

class UciController {
public:
    int run(std::istream& input, std::ostream& protocol,
            std::ostream& diagnostics);
    const Options& options() const noexcept { return options_; }

private:
    Options options_;
    eval::Evaluator evaluator_;
    std::filesystem::path active_nnue_file_;
    // One stderr diagnostic per failed NNUE session; guarded by the run
    // loop's protocol mutex and reset whenever NNUEFile changes.
    bool fallback_diagnosed_ = false;
    book::OpeningBook opening_book_;
};

}  // namespace uci
