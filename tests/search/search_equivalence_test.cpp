#include <cassert>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "chess/fen.hpp"
#include "search/search.hpp"

namespace {

std::string uci_move(const chess::Move& move) {
    std::string result;
    result += static_cast<char>('a' + chess::file_of(move.from));
    result += static_cast<char>('1' + chess::rank_of(move.from));
    result += static_cast<char>('a' + chess::file_of(move.to));
    result += static_cast<char>('1' + chess::rank_of(move.to));
    switch (move.promotion) {
    case chess::PieceType::Queen: result += 'q'; break;
    case chess::PieceType::Rook: result += 'r'; break;
    case chess::PieceType::Bishop: result += 'b'; break;
    case chess::PieceType::Knight: result += 'n'; break;
    default: break;
    }
    return result;
}

std::vector<std::pair<std::string, int>> load_positions() {
    std::ifstream input(GOLDEN_POSITIONS_PATH);
    assert(input);
    std::vector<std::pair<std::string, int>> positions;
    std::string line;
    while (std::getline(input, line)) {
        if (line.empty() || line.front() == '#') {
            continue;
        }
        const auto separator = line.find(';');
        const auto depth_at = line.find("depth ");
        assert(separator != std::string::npos && depth_at != std::string::npos);
        positions.emplace_back(line.substr(0, separator),
                               std::stoi(line.substr(depth_at + 6U)));
    }
    assert(!positions.empty());
    return positions;
}

std::string golden_rows() {
    std::ostringstream rows;
    rows << "fen\tdepth\tnodes\tscore\tbestmove\tpvs\taspiration\tnull\t"
            "lmr\tfutility\trazor\n";
    for (const auto& [fen, depth] : load_positions()) {
        const auto parsed = chess::parse_fen(fen);
        assert(std::holds_alternative<chess::Position>(parsed));
        search::SearchLimits limits;
        limits.depth = depth;
        const auto result =
            search::search(std::get<chess::Position>(parsed), limits);
        rows << fen << '\t' << result.depth << '\t' << result.nodes << '\t'
             << result.score << '\t' << uci_move(result.best_move) << '\t'
             << result.pvs_researches << '\t' << result.aspiration_researches
             << '\t' << result.null_move_cutoffs << '\t'
             << result.lmr_reductions << '\t' << result.futility_prunes << '\t'
             << result.razor_prunes << '\n';
    }
    return rows.str();
}

}  // namespace

int main(int argc, char** argv) {
    const auto actual = golden_rows();
    if (argc == 3 && std::string(argv[1]) == "--write") {
        std::ofstream(argv[2]) << actual;
        return 0;
    }
    std::ifstream golden(GOLDEN_RESULTS_PATH);
    if (!golden) {
        std::cerr << "missing golden file: " << GOLDEN_RESULTS_PATH << '\n';
        return 1;
    }
    std::stringstream expected;
    expected << golden.rdbuf();
    if (expected.str() != actual) {
        std::cerr << "search results differ from golden:\n" << actual;
        return 1;
    }
    return 0;
}
