#pragma once

#include <filesystem>
#include <iosfwd>
#include <string>
#include <string_view>
#include <utility>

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
    // A non-empty default network is loaded when run() first starts and
    // becomes the advertised NNUEFile default. If it cannot be loaded, run()
    // reports one diagnostic and the engine starts classical with an empty
    // default.
    UciController() = default;
    explicit UciController(std::filesystem::path default_nnue_file)
        : default_nnue_file_(std::move(default_nnue_file)) {}

    int run(std::istream& input, std::ostream& protocol,
            std::ostream& diagnostics);
    const Options& options() const noexcept { return options_; }

private:
    // Loads file into the evaluator; on failure the evaluator is unchanged.
    bool load_nnue(const std::string& file, std::string& error);

    std::filesystem::path default_nnue_file_;
    std::string default_nnue_option_;
    Options options_;
    eval::Evaluator evaluator_;
    std::filesystem::path active_nnue_file_;
    // One stderr diagnostic per failed NNUE session; guarded by the run
    // loop's protocol mutex and reset whenever NNUEFile changes.
    bool fallback_diagnosed_ = false;
    book::OpeningBook opening_book_;
};

}  // namespace uci
