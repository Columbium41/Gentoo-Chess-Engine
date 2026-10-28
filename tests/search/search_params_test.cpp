// Search parameter registry (search_params.hpp): bounds, lookup, JSON, and
// in a CHESS_SEARCH_TUNE build the setoption -> next-search behaviour.
#include <cassert>
#include <cstddef>
#include <set>
#include <sstream>
#include <string>
#include <variant>

#include "chess/fen.hpp"
#include "search/search.hpp"
#include "search/search_params.hpp"
#include "uci/uci.hpp"

namespace {

namespace params = search::params;

constexpr const char* kKiwipete =
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q2/PPPBBPPP/R3K2R w KQkq - 0 1";

std::uint64_t search_nodes(const char* fen, int depth) {
    const auto parsed = chess::parse_fen(fen);
    assert(std::holds_alternative<chess::Position>(parsed));
    search::SearchLimits limits;
    limits.depth = depth;
    return search::search(std::get<chess::Position>(parsed), limits).nodes;
}

std::string run_uci(const std::string& script, std::string& diagnostics) {
    uci::UciController controller;
    std::istringstream input(script);
    std::ostringstream protocol;
    std::ostringstream errors;
    controller.run(input, protocol, errors);
    diagnostics = errors.str();
    return protocol.str();
}

void test_registry() {
    static_assert(params::kCount >= 25 && params::kCount <= 50);
    std::set<std::string> names;
    for (std::size_t index = 0; index < params::kCount; ++index) {
        const auto& spec = params::kSpecs[index];
        assert(!spec.name.empty());
        assert(spec.min <= spec.value && spec.value <= spec.max);
        assert(spec.c_end > 0.0 && spec.r_end > 0.0);
        // A perturbation of c_end stays meaningful inside the range.
        assert(spec.c_end <= (spec.max - spec.min) / 2.0);
        assert(names.insert(std::string(spec.name)).second);
        assert(params::find(spec.name) == index);
        // Every parameter starts at its default.
        assert(params::active(static_cast<params::Id>(index)) == spec.value);
    }
    assert(params::find("rfpmargin") ==
           static_cast<std::size_t>(params::Id::RfpMargin));
    assert(params::find("NoSuchParam") == params::kCount);
    // Defaults after SPSA pass 1 (spot checks).
    assert(params::defaults::RfpMargin == 91);
    assert(params::defaults::LmrBase == 73 &&
           params::defaults::LmrDivisor == 228);
    assert(params::defaults::LmrCutNode == 971);
    assert(params::defaults::AspWindow == 16);
    assert(SEARCH_PARAM(SingularMargin) == 16);

    const auto json = params::to_json();
    assert(json.front() == '{' && json.back() == '}');
    assert(json.find(params::kTunable ? "\"tunable\":true"
                                      : "\"tunable\":false") !=
           std::string::npos);
    for (const auto& spec : params::kSpecs) {
        assert(json.find("\"name\":\"" + std::string(spec.name) + "\"") !=
               std::string::npos);
    }
}

void test_default_build() {
    // Parameters are compile-time constants: setoption is rejected.
    assert(!params::set_pending("RfpMargin", 100));
    params::apply_pending();
    assert(params::active(params::Id::RfpMargin) == params::defaults::RfpMargin);
    std::string diagnostics;
    const auto output = run_uci(
        "uci\nsetoption name RfpMargin value 100\nquit\n", diagnostics);
    assert(output.find("option name RfpMargin") == std::string::npos);
    assert(diagnostics.find("unknown option") != std::string::npos);
}

void test_tune_build() {
    // Validation: unknown names and out-of-range values are rejected.
    assert(!params::set_pending("NoSuchParam", 1));
    assert(!params::set_pending("RfpMargin", 39));
    assert(!params::set_pending("RfpMargin", 201));

    const auto baseline_start = search_nodes(
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", 9);
    const auto baseline_kiwi = search_nodes(kKiwipete, 7);

    // Pending values do not change the active ones until apply_pending().
    assert(params::set_pending("lmrbase", 150));
    assert(params::set_pending("LmrDivisor", 150));
    assert(params::set_pending("RfpMargin", 200));
    assert(params::active(params::Id::LmrBase) == params::defaults::LmrBase);
    assert(search_nodes(kKiwipete, 7) == baseline_kiwi);
    params::apply_pending();
    assert(params::active(params::Id::LmrBase) == 150);
    assert(params::active(params::Id::RfpMargin) == 200);
    // Much larger reductions (rebuilt LMR table) search far fewer nodes.
    const auto tuned_kiwi = search_nodes(kKiwipete, 7);
    assert(tuned_kiwi != baseline_kiwi);
    assert(tuned_kiwi < baseline_kiwi);

    // Back to the defaults: identical node counts (the table is rebuilt).
    params::reset_defaults();
    assert(search_nodes(kKiwipete, 7) == baseline_kiwi);
    assert(search_nodes(
               "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
               9) == baseline_start);

    // UCI: the parameters are spin options; setoption applies at the next
    // go, and tuneparams reports the values the next search uses.
    std::string diagnostics;
    const auto output = run_uci(
        "uci\n"
        "setoption name NNUEFile value\n"
        "setoption name RfpMargin value 41\n"
        "setoption name AspWindow value 5\n"
        "tuneparams\n"
        "quit\n",
        diagnostics);
    assert(output.find("option name RfpMargin type spin default 91 min 40 "
                       "max 200\n") != std::string::npos);
    assert(output.find("option name LmrCutNode type spin default 971 min 0 "
                       "max 2048\n") != std::string::npos);
    assert(output.find("\"name\":\"RfpMargin\",\"value\":41,") !=
           std::string::npos);
    // AspWindow 5 is below its minimum (6): rejected with a diagnostic.
    assert(output.find("\"name\":\"AspWindow\",\"value\":16,") !=
           std::string::npos);
    assert(diagnostics.find("invalid option") != std::string::npos);
    assert(params::active(params::Id::RfpMargin) == 41);
    params::reset_defaults();
}

}  // namespace

int main() {
    test_registry();
    if constexpr (params::kTunable) {
        test_tune_build();
    } else {
        test_default_build();
    }
    return 0;
}
