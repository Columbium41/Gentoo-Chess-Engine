#pragma once

#include <cstdint>
#include <memory>
#include <optional>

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
    bool uses_nnue() const noexcept;
    std::uint64_t generation() const noexcept { return generation_; }

    Score evaluate_fast(const chess::Position& position) const;
    Score evaluate_fast(const chess::Position& position,
                        const nnue::Accumulator* accumulator) const;
    Score evaluate(const chess::Position& position) const;
    nnue::Accumulator make_accumulator() const noexcept;

private:
    std::shared_ptr<const nnue::NnueNetwork> network_;
    std::uint64_t generation_ = 0;
};

}  // namespace eval
