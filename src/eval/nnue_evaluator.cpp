#include "eval/evaluator.hpp"

#include <utility>

namespace eval {

Evaluator::Evaluator(
    std::shared_ptr<const nnue::NnueNetwork> network) noexcept
    : network_(std::move(network)) {}

void Evaluator::set_nnue(
    std::shared_ptr<const nnue::NnueNetwork> network) noexcept {
    network_ = std::move(network);
}

void Evaluator::clear_nnue() noexcept {
    network_.reset();
}

bool Evaluator::uses_nnue() const noexcept {
    return static_cast<bool>(network_);
}

Score Evaluator::evaluate_fast(const chess::Position& position) const {
    return network_ != nullptr ? network_->evaluate(position)
                               : evaluate_classical_fast(position);
}

Score Evaluator::evaluate(const chess::Position& position) const {
    return network_ != nullptr ? network_->evaluate(position)
                               : evaluate_classical(position);
}

}  // namespace eval
