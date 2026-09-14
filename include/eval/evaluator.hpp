#pragma once

#include "chess/position.hpp"

namespace eval {

using Score = int;

inline constexpr Score kMateScore = 30000;
inline constexpr Score kNormalEvaluationLimit = 10000;

Score evaluate_classical_fast(const chess::Position& position);
Score evaluate_classical(const chess::Position& position);

}  // namespace eval
