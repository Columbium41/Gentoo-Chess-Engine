#pragma once

#include <atomic>
#include <cstdint>
#include <cstddef>
#include <functional>
#include <memory>
#include <optional>
#include <thread>
#include <vector>

#include "chess/move.hpp"
#include "chess/position.hpp"
#include "eval/evaluator.hpp"
#include "nnue/accumulator.hpp"
#include "search/correction_history.hpp"
#include "search/move_ordering.hpp"
#include "search/search_limits.hpp"
#include "search/transposition_table.hpp"

namespace search {

class SearchStorage;

#ifdef CHESS_ENGINE_NNUE_TEST_ACCESS
namespace nnue_test_access {
struct SearchStorageAccess;
}  // namespace nnue_test_access
#endif

struct SearchResult {
    chess::Move best_move{};
    Score score = 0;
    int depth = 0;
    std::uint64_t nodes = 0;
    std::uint32_t pvs_researches = 0;
    std::uint32_t aspiration_researches = 0;
    std::uint32_t null_move_cutoffs = 0;
    std::uint32_t lmr_reductions = 0;
    std::uint32_t futility_prunes = 0;
    std::uint32_t razor_prunes = 0;
    // Diagnostics only (not part of search_equivalence goldens): null-move
    // fail-highs that ran a verification search, quiet moves skipped by late
    // move pruning, and moves skipped by main-search SEE pruning.
    std::uint32_t null_move_verifications = 0;
    std::uint32_t late_move_prunes = 0;
    std::uint32_t see_prunes = 0;
    // Diagnostics only (not part of search_equivalence goldens): reduced
    // captures/promotions, and LMR fail-high re-searches whose depth was
    // raised (deeper) or lowered (shallower) by one ply.
    std::uint32_t lmr_capture_reductions = 0;
    std::uint32_t lmr_deeper_researches = 0;
    std::uint32_t lmr_shallower_researches = 0;
    // Diagnostics only (not part of search_equivalence goldens): quiet moves
    // skipped by continuation-history pruning; singular-extension tests
    // (excluded-move searches) and their outcomes: single (+1) and double
    // (+2) extensions, multi-cut returns, and negative (-1) extensions.
    std::uint32_t history_prunes = 0;
    std::uint32_t singular_searches = 0;
    std::uint32_t singular_extensions = 0;
    std::uint32_t double_extensions = 0;
    std::uint32_t multi_cuts = 0;
    std::uint32_t negative_extensions = 0;
    // Diagnostics only (not part of search_equivalence goldens): quiescence
    // nodes, those entered in check, the deepest quiescence ply, and the
    // deepest ply reached by any node (selective depth).
    std::uint64_t quiescence_nodes = 0;
    std::uint64_t quiescence_in_check_nodes = 0;
    int max_quiescence_ply = 0;
    int max_ply = 0;
    std::vector<chess::Move> principal_variation;
};

SearchResult search(chess::Position position, const SearchLimits& limits);

// Late-move reduction inputs for one move (exposed for tests).
struct LateMoveReductionInput {
    int depth = 0;
    // 0-based position of the move in the node's ordered move list.
    int move_index = 0;
    // Not a capture and not a promotion.
    bool quiet = true;
    // Expected cut node (see negamax in search.cpp).
    bool cut_node = false;
    // The node is, or its TT entry says it was, on the principal variation.
    bool tt_pv = false;
    bool improving = false;
    // The node's TT move is a capture (quiet moves only).
    bool tt_move_capture = false;
    // The move is one of this ply's killers (quiet moves only).
    bool killer = false;
    // Combined quiet history of the move (butterfly + continuation, see
    // quiet_history), in [-kQuietHistoryMax, kQuietHistoryMax] (quiet moves
    // only).
    int history = 0;
    bool gives_check = false;
};

// Plies to reduce an eligible late move by, in [0, depth - 2]. Computed in
// 1/1024-ply units and rounded to the nearest ply:
//   base = log table (quiet) or log table - 1 (capture/promotion)
//   + cut_node - tt_pv + !improving - gives_check
//   quiet only: + tt_move_capture - killer - history / (kQuietHistoryMax / 2)
// so a move at the combined history bound recovers two plies.
int late_move_reduction(const LateMoveReductionInput& input) noexcept;

// Exposed for tests: runs one zero-window (beta - 1, beta) search node at ply
// 1 of `position` at `depth` with `excluded` skipped, exactly as a
// singular-extension search runs it, against `table` (fresh history tables,
// classical evaluation). Returns the node's score.
Score excluded_move_search(const chess::Position& position,
                           chess::Move excluded, int depth, Score beta,
                           TranspositionTable& table);

// Upper bound for SearchController::set_threads (the UCI Threads maximum).
inline constexpr std::size_t kMaxSearchThreads = 64;

class SearchController;

class SearchStorage {
public:
    SearchStorage();
    ~SearchStorage();
    SearchStorage(const SearchStorage&) = delete;
    SearchStorage& operator=(const SearchStorage&) = delete;

    void set_position(const chess::Position& position);
    void set_evaluator(const eval::Evaluator* evaluator) noexcept;
    void resize_transposition_table(std::size_t megabytes);
    void clear_transposition_table();
    // Butterfly, continuation and capture history persist across searches
    // (halved at the start of each one when kHistoryAging is on), and pawn
    // correction history persists unchanged; clear_history resets all of
    // them for the main and helper threads (ucinewgame). Call only while no
    // search is running.
    void clear_history() noexcept;
    const ButterflyHistory& history() const noexcept;
    const ContinuationHistory& continuation_history() const noexcept;
    const CaptureHistory& capture_history() const noexcept;
    const PawnCorrectionHistory& correction_history() const noexcept;
    std::size_t transposition_table_capacity() const noexcept;
    const SearchResult& result() const noexcept;
    // Search threads used by SearchController (1 = the main thread only).
    // Allocates per-helper data (position, accumulator, search stacks) so a
    // search never allocates. Call only while no search is running.
    void set_thread_count(std::size_t threads);
    std::size_t thread_count() const noexcept { return helpers_.size() + 1U; }

private:
    chess::Position position_;
    SearchResult result_;
    TranspositionTable transposition_table_;
    // Main-thread quiet-move, continuation and capture history (helpers own
    // theirs).
    std::unique_ptr<ButterflyHistory> history_;
    std::unique_ptr<ContinuationHistory> continuation_history_;
    std::unique_ptr<CaptureHistory> capture_history_;
    // Main-thread pawn correction history (helpers own theirs).
    std::unique_ptr<PawnCorrectionHistory> correction_history_;
    void age_history() noexcept;
    // An evaluator-contract change resets everything a search carries over:
    // the TT and every thread's move-ordering and correction history.
    void clear_search_state() noexcept;
    // TT scores are valid only for one evaluator contract: the evaluator
    // object, its generation (setter/assignment), the installed network's
    // content revision, and whether its NNUE session has failed over to
    // classical evaluation. Any change clears the table before reuse.
    struct EvaluatorState {
        std::uint64_t generation = 0;
        std::uint64_t network_revision = 0;
        bool nnue_failed = false;

        bool operator==(const EvaluatorState&) const = default;
    };
    static EvaluatorState evaluator_state(
        const eval::Evaluator* evaluator) noexcept;

    const eval::Evaluator* evaluator_ = nullptr;
    EvaluatorState evaluator_state_{};
    bool nnue_rebuild_reference_ = false;
    // Reused across searches so the accumulator's snapshot stack is
    // allocated once per network (when the evaluator is set or its network
    // changes), never inside a search.
    std::optional<nnue::Accumulator> accumulator_;
    std::uint64_t accumulator_revision_ = 0;
    void prepare_accumulator() noexcept;

    // Lazy SMP (thread_count() > 1, driven by SearchController). Helpers
    // search the same root with their own data and share the TT, the
    // evaluator and an aggregated node counter. prepare runs on the owning
    // thread before any worker starts; finish runs after every helper has
    // been joined (it reports total nodes and clears the TT if the NNUE
    // session failed during the search).
    struct HelperThread;
    std::vector<std::unique_ptr<HelperThread>> helpers_;
    std::atomic<std::uint64_t> shared_nodes_{0};
    void prepare_parallel_search();
    void run_parallel_main(const SearchLimits& limits);
    void run_helper(std::size_t index, const std::atomic<bool>* stop);
    void finish_parallel_search();

    friend void search(SearchStorage& storage, const SearchLimits& limits);
    friend class SearchController;
#ifdef CHESS_ENGINE_NNUE_TEST_ACCESS
    friend struct nnue_test_access::SearchStorageAccess;
#endif
};

void search(SearchStorage& storage, const SearchLimits& limits);

// Lifecycle methods are called by one owning thread. searching() is safe to
// poll from other threads; completion runs on the worker before it becomes idle.
// Completion must not throw or call lifecycle methods on this controller.
class SearchController {
public:
    explicit SearchController(
        std::function<void(const SearchResult&)> completion = {});
    ~SearchController();

    void start(chess::Position position, SearchLimits limits);
    void set_evaluator(const eval::Evaluator* evaluator);
    void set_hash_size(std::size_t megabytes);
    void new_game();
    // Stops and joins any search, then uses `threads` search threads
    // (clamped to 1..kMaxSearchThreads). The shared TT is kept.
    void set_threads(std::size_t threads);
    std::size_t threads() const noexcept { return storage_.thread_count(); }
    // The main thread's quiet-move history; read only while idle.
    const ButterflyHistory& history() const noexcept {
        return storage_.history();
    }
    const PawnCorrectionHistory& correction_history() const noexcept {
        return storage_.correction_history();
    }
    void request_stop();
    void wait();
    bool searching() const;

private:
    SearchStorage storage_;
    std::function<void(const SearchResult&)> completion_;
    const eval::Evaluator* evaluator_ = nullptr;
    // External stop (request_stop): ends the main thread's search and, for
    // unbounded infinite searches, releases the final wait.
    std::atomic<bool> stop_{false};
    // Stops helper threads; set by request_stop and by the main thread when
    // its own search ends. Never waited on.
    std::atomic<bool> helpers_stop_{false};
    std::atomic<bool> searching_{false};
    // Helper threads of the current search. Started by start() on the owning
    // thread and joined by the main worker before it reports; the owning
    // thread touches them only after joining worker_.
    std::vector<std::jthread> helpers_;
    std::jthread worker_;
};

}  // namespace search
