#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>

#include "chess/position.hpp"
#include "nnue/accumulator.hpp"
#include "nnue/nnue.hpp"

namespace eval {

using Score = int;

inline constexpr Score kMateScore = 30000;
inline constexpr Score kNormalEvaluationLimit = nnue::kNormalScoreLimit;

bool is_insufficient_material(const chess::Position& position);
std::optional<Score> terminal_evaluation(const chess::Position& position);
Score evaluate_classical_fast(const chess::Position& position);
Score evaluate_classical(const chess::Position& position);
// NNUE outputs teacher-space t = tanh(cp / 800) (training/teacher.py,
// TARGET_TEMPERATURE_CP = 400); search margins are in centipawns.
Score nnue_centipawns(float normalized) noexcept;

class Evaluator {
public:
    explicit Evaluator(
        std::shared_ptr<const nnue::NnueNetwork> network = {}) noexcept;
    Evaluator(const Evaluator& other) noexcept;
    Evaluator(Evaluator&& other) noexcept;
    Evaluator& operator=(const Evaluator& other) noexcept;
    Evaluator& operator=(Evaluator&& other) noexcept;

    void set_nnue(std::shared_ptr<const nnue::NnueNetwork> network) noexcept;
    void clear_nnue() noexcept;
    // True when an NNUE network is configured, even if its session has
    // failed and evaluations are now served by the classical fallback.
    bool uses_nnue() const noexcept;
    std::uint64_t generation() const noexcept { return generation_; }
    // Revision of the installed network contents (0 without NNUE).
    std::uint64_t network_revision() const noexcept;

    // NNUE session failure contract: the first inference exception marks the
    // configured NNUE session failed. From then on, every evaluation uses the
    // classical evaluator until set_nnue/clear_nnue/assignment starts a new
    // session, so a failed session never alternates evaluator contracts.
    bool nnue_failed() const noexcept;
    // Number of evaluations served by the classical fallback in this session.
    std::uint64_t fallback_count() const noexcept;
    // "nnue", "classical", or "classical_fallback" (failed NNUE session).
    const char* active_backend() const noexcept;
    // Bounded reason recorded at the first failure; empty when not failed.
    std::string failure_reason() const;

    Score evaluate_fast(const chess::Position& position) const;
    Score evaluate_fast(const chess::Position& position,
                        const nnue::Accumulator* accumulator) const;
    Score evaluate(const chess::Position& position) const;
    // NNUE runtime units (output * output_scale) for the UCI eval contract;
    // evaluate/evaluate_fast return centipawns for search.
    Score evaluate_runtime_units(const chess::Position& position) const;
    nnue::Accumulator make_accumulator() const noexcept;

private:
    static constexpr std::size_t kReasonCapacity = 160;

    Score fallback(const chess::Position& position,
                   const char* reason) const;
    void copy_failure_state(const Evaluator& other) noexcept;
    void reset_failure_state() noexcept;

    std::shared_ptr<const nnue::NnueNetwork> network_;
    std::uint64_t generation_ = 0;
    mutable std::atomic<bool> failed_{false};
    // Set by the one thread that records the failure reason.
    mutable std::atomic<bool> failure_claimed_{false};
    mutable std::atomic<std::uint64_t> fallback_count_{0};
    mutable std::array<char, kReasonCapacity> failure_reason_{};
};

}  // namespace eval
