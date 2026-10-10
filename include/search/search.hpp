#pragma once

#include <cstdint>
#include <cstddef>
#include <functional>
#include <optional>
#include <thread>
#include <vector>

#include "chess/move.hpp"
#include "chess/position.hpp"
#include "eval/evaluator.hpp"
#include "nnue/accumulator.hpp"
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

class SearchStorage {
public:
    SearchStorage();

    void set_position(const chess::Position& position);
    void set_evaluator(const eval::Evaluator* evaluator) noexcept;
    void resize_transposition_table(std::size_t megabytes);
    void clear_transposition_table();
    std::size_t transposition_table_capacity() const noexcept;
    const SearchResult& result() const noexcept;

private:
    chess::Position position_;
    SearchResult result_;
    TranspositionTable transposition_table_;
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

    friend void search(SearchStorage& storage, const SearchLimits& limits);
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
    void request_stop();
    void wait();
    bool searching() const;

private:
    SearchStorage storage_;
    std::function<void(const SearchResult&)> completion_;
    const eval::Evaluator* evaluator_ = nullptr;
    std::atomic<bool> stop_{false};
    std::atomic<bool> searching_{false};
    std::jthread worker_;
};

}  // namespace search
