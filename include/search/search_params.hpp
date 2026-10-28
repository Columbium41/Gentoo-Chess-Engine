#pragma once

#include <array>
#include <cstddef>
#include <string>
#include <string_view>

// Tunable search parameters.
//
// Every parameter is listed once in CHESS_SEARCH_PARAMS as
//     X(name, default, min, max, c_end, r_end)
// where c_end is the recommended final SPSA perturbation (in parameter
// units) and r_end the final SPSA learning rate (Fishtest convention:
// a_end = r_end * c_end^2).
//
// Default build (CHESS_SEARCH_TUNE=0): SEARCH_PARAM(name) is the constexpr
// default, so the search is compiled exactly as with hard-coded constants.
// Tuning build (CHESS_SEARCH_TUNE=1): SEARCH_PARAM(name) reads the active
// value. UCI setoption writes a pending value (set_pending); apply_pending()
// copies pending values to the active ones and rebuilds derived tables. It
// is called before a search starts, never while one runs, so Lazy SMP
// threads see one consistent set for the whole search.
#ifndef CHESS_SEARCH_TUNE
#define CHESS_SEARCH_TUNE 0
#endif

// clang-format off
#define CHESS_SEARCH_PARAMS(X)                                              \
    /* Reverse futility: margin * (depth - improving), depth <= RfpDepth. */ \
    X(RfpMargin,             91,   40,  200,    8, 0.002)                  \
    X(RfpDepth,               8,    4,   12,    1, 0.002)                  \
    /* Razoring at depth <= 2: eval + RazorMargin * depth <= alpha. */      \
    X(RazorMargin,          200,   80,  500,   15, 0.002)                  \
    /* Move-loop futility: eval + base + perDepth * lmrDepth <= alpha. */   \
    X(FutilityBase,         101,   20,  250,    8, 0.002)                  \
    X(FutilityPerDepth,     101,   40,  250,    8, 0.002)                  \
    X(FutilityMaxDepth,       8,    4,   12,    1, 0.002)                  \
    /* Late move pruning: count >= (LmpBase + d^2) / (2 - improving). */   \
    X(LmpBase,                3,    1,   10,    1, 0.002)                  \
    X(LmpDepth,               8,    4,   12,    1, 0.002)                  \
    /* SEE pruning thresholds. */                                           \
    X(SeeQuietMargin,        25,    8,   60,    3, 0.002)                  \
    X(SeeCaptureMargin,      91,   40,  180,    6, 0.002)                  \
    X(SeeCaptureHistDivisor, 64,   16,  256,    8, 0.002)                  \
    /* Null move: R = base + d / depthDiv + min((eval-beta)/evalDiv, max). */\
    X(NmpBase,                2,    2,    5,    1, 0.002)                  \
    X(NmpDepthDivisor,        4,    2,    6,    1, 0.002)                  \
    X(NmpEvalDivisor,       199,  100,  400,   15, 0.002)                  \
    X(NmpEvalMax,             3,    1,    6,    1, 0.002)                  \
    X(NmpVerifyDepth,        12,    8,   20,    1, 0.002)                  \
    /* LMR table: base/100 + log(d) * log(i) / (divisor/100). */            \
    X(LmrBase,               73,    0,  150,    8, 0.002)                  \
    X(LmrDivisor,           228,  150,  350,   12, 0.002)                  \
    /* LMR adjustments in 1/1024 ply. */                                    \
    X(LmrCutNode,           971,    0, 2048,   96, 0.002)                  \
    X(LmrTtPv,             1024,    0, 2048,   96, 0.002)                  \
    X(LmrNotImproving,     1027,    0, 2048,   96, 0.002)                  \
    X(LmrGivesCheck,       1024,    0, 2048,   96, 0.002)                  \
    X(LmrTtCapture,        1024,    0, 2048,   96, 0.002)                  \
    X(LmrKiller,           1024,    0, 2048,   96, 0.002)                  \
    X(LmrCapture,          1032,    0, 2048,   96, 0.002)                  \
    X(LmrHistoryDivisor,     28,   12,   64,    2, 0.002)                  \
    /* Deeper/shallower re-search margins. */                               \
    X(DeeperBase,            40,   10,  100,    5, 0.002)                  \
    X(DeeperPerDepth,         2,    0,    8,    1, 0.002)                  \
    X(ShallowerMargin,        8,    0,   30,    2, 0.002)                  \
    /* History bonus/malus: min(quad * d^2 + linear * d, max). */           \
    X(HistBonusQuad,         16,    4,   32,  1.5, 0.002)                  \
    X(HistBonusLinear,       32,    0,   96,    4, 0.002)                  \
    X(HistBonusMax,        1200,  400, 3000,  100, 0.002)                  \
    X(HistMalusQuad,         16,    4,   32,  1.5, 0.002)                  \
    X(HistMalusLinear,       32,    0,   96,    4, 0.002)                  \
    X(HistMalusMax,        1200,  400, 3000,  100, 0.002)                  \
    /* Continuation-history pruning margin (per depth). */                  \
    X(HistPruneMargin,     2000,  500, 5000,  200, 0.002)                  \
    /* Capture ordering: capture history / divisor. */                      \
    X(CaptHistOrderDivisor,   4,    1,   16,    1, 0.002)                  \
    /* Singular extensions: margin in 1/16 cp per depth. */                 \
    X(SingularMinDepth,       6,    4,   10,    1, 0.002)                  \
    X(SingularMargin,        16,    0,   64,    3, 0.002)                  \
    X(SingularDoubleMargin,  20,    0,   60,    3, 0.002)                  \
    /* Pawn correction history (max bonus = limit / 4). */                  \
    X(CorrGrain,              8,    2,   32,    1, 0.002)                  \
    X(CorrLimit,           1024,  256, 4096,   64, 0.002)                  \
    X(CorrDepthDivisor,       8,    2,   16,    1, 0.002)                  \
    /* Initial aspiration half-window (centipawns). */                      \
    X(AspWindow,             16,    6,   50,    2, 0.002)
// clang-format on

namespace search::params {

struct Spec {
    std::string_view name;
    int value;
    int min;
    int max;
    double c_end;
    double r_end;
};

enum class Id : std::size_t {
#define CHESS_SEARCH_PARAM_ID(name, value, min, max, c_end, r_end) name,
    CHESS_SEARCH_PARAMS(CHESS_SEARCH_PARAM_ID)
#undef CHESS_SEARCH_PARAM_ID
};

inline constexpr std::array kSpecs{
#define CHESS_SEARCH_PARAM_SPEC(name, value, min, max, c_end, r_end) \
    Spec{#name, value, min, max, c_end, r_end},
    CHESS_SEARCH_PARAMS(CHESS_SEARCH_PARAM_SPEC)
#undef CHESS_SEARCH_PARAM_SPEC
};
inline constexpr std::size_t kCount = kSpecs.size();

constexpr bool specs_valid() {
    for (const auto& spec : kSpecs) {
        if (spec.min > spec.max || spec.value < spec.min ||
            spec.value > spec.max || !(spec.c_end > 0.0) ||
            !(spec.r_end > 0.0)) {
            return false;
        }
    }
    return true;
}
static_assert(specs_valid(), "search parameter defaults must lie in bounds");

// The default value of every parameter as a named constant.
namespace defaults {
#define CHESS_SEARCH_PARAM_DEFAULT(name, value, min, max, c_end, r_end) \
    inline constexpr int name = value;
CHESS_SEARCH_PARAMS(CHESS_SEARCH_PARAM_DEFAULT)
#undef CHESS_SEARCH_PARAM_DEFAULT
}  // namespace defaults

inline constexpr bool kTunable = CHESS_SEARCH_TUNE != 0;

#if CHESS_SEARCH_TUNE
// Active values; written only by apply_pending()/reset_defaults() while no
// search runs.
extern std::array<int, kCount> g_active;
inline int get(Id id) noexcept { return g_active[static_cast<std::size_t>(id)]; }
#define SEARCH_PARAM(name) (::search::params::get(::search::params::Id::name))
// Functions whose results depend on parameters cannot be constexpr.
#define CHESS_PARAM_CONSTEXPR inline
#else
#define SEARCH_PARAM(name) (::search::params::defaults::name)
#define CHESS_PARAM_CONSTEXPR constexpr
#endif

// Index of a parameter by (case-insensitive) name, or kCount.
std::size_t find(std::string_view name) noexcept;
// The active value (the default in the default build).
int active(Id id) noexcept;
// Tuning build: stores `value` as the pending value of `name` and returns
// true when the name is known and the value within [min, max]. The default
// build always returns false.
bool set_pending(std::string_view name, int value) noexcept;
// Tuning build: makes the pending values active and rebuilds derived tables
// (the LMR table). Must not be called while a search runs. No-op otherwise.
void apply_pending();
// Tuning build: resets pending and active values to the defaults.
void reset_defaults();
// One line of JSON describing every parameter (name, value = active value,
// min, max, c_end, r_end), for training.spsa.
std::string to_json();

// Defined in search.cpp: rebuilds the LMR table from the active values.
void rebuild_reduction_table();

}  // namespace search::params
