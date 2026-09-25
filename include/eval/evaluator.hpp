#pragma once

#include <memory>

#include "chess/position.hpp"
#include "nnue/accumulator.hpp"
#include "nnue/nnue.hpp"

namespace eval {

using Score = int;

inline constexpr Score kMateScore = 30000;
inline constexpr Score kNormalEvaluationLimit = 10000;

Score evaluate_classical_fast(const chess::Position& position);
Score evaluate_classical(const chess::Position& position);

class Evaluator {
public:
    explicit Evaluator(
        std::shared_ptr<const nnue::NnueNetwork> network = {}) noexcept;

    void set_nnue(std::shared_ptr<const nnue::NnueNetwork> network) noexcept;
    void clear_nnue() noexcept;
    bool uses_nnue() const noexcept;

    Score evaluate_fast(const chess::Position& position) const;
    Score evaluate_fast(const chess::Position& position,
                        const nnue::Accumulator* accumulator) const;
    Score evaluate(const chess::Position& position) const;
    nnue::Accumulator make_accumulator() const noexcept;

private:
    std::shared_ptr<const nnue::NnueNetwork> network_;
};

}  // namespace eval
