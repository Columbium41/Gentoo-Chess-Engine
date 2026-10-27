#include <cassert>
#include <cstdint>
#include <fstream>
#include <sstream>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "chess/fen.hpp"
#include "chess/movegen.hpp"
#include "search/search.hpp"

namespace {

struct TacticalPosition {
    chess::Position position;
    std::string best_move;
    int depth = 0;
    search::Score score = 0;
};

bool same_move(const chess::Move& lhs, const chess::Move& rhs) {
    return lhs.from == rhs.from && lhs.to == rhs.to &&
           lhs.promotion == rhs.promotion && lhs.flag == rhs.flag;
}

bool is_legal(const chess::Position& position, const chess::Move& move) {
    const auto moves = chess::generate_legal_moves(position);
    for (std::uint16_t index = 0; index < moves.size; ++index) {
        if (same_move(moves.moves[index], move)) {
            return true;
        }
    }
    return false;
}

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

std::vector<TacticalPosition> load_positions() {
    std::ifstream input(TACTICAL_POSITIONS_PATH);
    assert(input);

    std::vector<TacticalPosition> positions;
    std::string line;
    while (std::getline(input, line)) {
        if (line.empty() || line.front() == '#') {
            continue;
        }
        const auto first_operation = line.find(';');
        assert(first_operation != std::string::npos);
        std::istringstream fen_and_best_move(line.substr(0, first_operation));
        std::string board;
        std::string side;
        std::string castling;
        std::string en_passant;
        std::string operation;
        std::string best_move;
        fen_and_best_move >> board >> side >> castling >> en_passant >>
            operation >> best_move;
        assert(operation == "bm");
        const auto parsed = chess::parse_fen(
            board + " " + side + " " + castling + " " + en_passant +
            " 0 1");
        assert(std::holds_alternative<chess::Position>(parsed));

        const auto depth_at = line.find("depth ");
        const auto score_at = line.find("score ");
        assert(depth_at != std::string::npos);
        assert(score_at != std::string::npos);
        positions.push_back(TacticalPosition{
            std::get<chess::Position>(parsed),
            best_move,
            std::stoi(line.substr(depth_at + 6U)),
            std::stoi(line.substr(score_at + 6U)),
        });
    }
    assert(!positions.empty());
    return positions;
}

void assert_legal_pv(const chess::Position& root,
                     const search::SearchResult& result) {
    auto position = root;
    for (const auto& move : result.principal_variation) {
        assert(is_legal(position, move));
        chess::StateInfo state;
        chess::make_move(position, move, state);
    }
}

}  // namespace

int main() {
    std::uint64_t total_nodes = 0;
    std::uint32_t total_pvs_researches = 0;
    std::uint32_t total_aspiration_researches = 0;
    std::uint32_t total_null_move_cutoffs = 0;
    std::uint32_t total_lmr_reductions = 0;
    std::uint32_t total_futility_prunes = 0;
    std::uint32_t total_razor_prunes = 0;
    for (const auto& tactical : load_positions()) {
        search::SearchLimits limits;
        limits.depth = tactical.depth;
        const auto result = search::search(tactical.position, limits);

        assert(result.depth == tactical.depth);
        assert(result.score == tactical.score);
        assert(uci_move(result.best_move) == tactical.best_move);
        assert(!result.principal_variation.empty());
        assert(same_move(result.principal_variation.front(), result.best_move));
        assert_legal_pv(tactical.position, result);
        total_nodes += result.nodes;
        total_pvs_researches += result.pvs_researches;
        total_aspiration_researches += result.aspiration_researches;
        total_null_move_cutoffs += result.null_move_cutoffs;
        total_lmr_reductions += result.lmr_reductions;
        total_futility_prunes += result.futility_prunes;
        total_razor_prunes += result.razor_prunes;
    }

    // These counters prove the real search took the null-window and
    // out-of-window paths while the EPD assertions protect tactical results.
    assert(total_pvs_researches > 0U);
    assert(total_aspiration_researches > 0U);
    assert(total_futility_prunes > 0U);
    assert(total_razor_prunes > 0U);
    assert(total_nodes < 50'000U);

    const auto quiet_position_result = chess::parse_fen(
        "4k3/8/8/8/8/8/8/1N2K1N1 w - - 0 1");
    assert(std::holds_alternative<chess::Position>(quiet_position_result));
    search::SearchLimits quiet_limits;
    quiet_limits.depth = 4;
    const auto quiet_result = search::search(
        std::get<chess::Position>(quiet_position_result), quiet_limits);
    assert(quiet_result.lmr_reductions > 0U);
    assert(!quiet_result.principal_variation.empty());

    // Stage 2 pruning at a middlegame depth: null move (eval >= beta,
    // R = 3 + depth/3 + min((eval - beta)/200, 3)), late move pruning,
    // main-search SEE pruning and futility by predicted LMR depth all fire,
    // and the result stays a complete legal search.
    {
        const auto parsed = chess::parse_fen(
            "r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - "
            "0 1");
        assert(std::holds_alternative<chess::Position>(parsed));
        const auto& position = std::get<chess::Position>(parsed);
        search::SearchLimits limits;
        limits.depth = 8;
        const auto result = search::search(position, limits);
        assert(result.depth == 8);
        assert(result.null_move_cutoffs > 0U);
        assert(result.late_move_prunes > 0U);
        assert(result.see_prunes > 0U);
        assert(result.futility_prunes > 0U);
        assert(!result.principal_variation.empty());
        assert_legal_pv(position, result);
    }

    // Null-move verification (depth >= 12): the zugzwang-prone endgame
    // 1. Rf1! still has a pass available to White (the rook), so deep
    // null-move fail-highs are re-searched without null moves.
    {
        const auto parsed =
            chess::parse_fen("8/8/p1p5/1p5p/1P5p/8/PPP2K1p/4R1rk w - - 0 1");
        assert(std::holds_alternative<chess::Position>(parsed));
        const auto& position = std::get<chess::Position>(parsed);
        search::SearchLimits limits;
        limits.depth = 16;
        const auto result = search::search(position, limits);
        assert(result.null_move_verifications > 0U);
        assert(uci_move(result.best_move) == "e1f1");
        assert_legal_pv(position, result);
    }

    // Stage 3 late-move reductions at a middlegame depth: captures are
    // reduced too, and reduced fail-highs are re-searched one ply deeper or
    // shallower depending on how far they beat the best score.
    {
        const auto parsed = chess::parse_fen(
            "r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - "
            "0 1");
        assert(std::holds_alternative<chess::Position>(parsed));
        const auto& position = std::get<chess::Position>(parsed);
        search::SearchLimits limits;
        limits.depth = 10;
        const auto result = search::search(position, limits);
        assert(result.depth == 10);
        assert(result.lmr_reductions > 0U);
        assert(result.lmr_capture_reductions > 0U);
        assert(result.lmr_capture_reductions < result.lmr_reductions);
        assert(result.lmr_deeper_researches > 0U);
        assert(result.lmr_shallower_researches > 0U);
        assert(!result.principal_variation.empty());
        assert_legal_pv(position, result);
    }
}
