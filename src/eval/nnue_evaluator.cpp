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

Score Evaluator::evaluate_fast(const chess::Position& position,
                               const nnue::Accumulator* accumulator) const {
    if (network_ != nullptr && accumulator != nullptr &&
        accumulator->is_compatible(*network_)) {
        return network_->evaluate(*accumulator, position.side_to_move());
    }
    return evaluate_fast(position);
}

Score Evaluator::evaluate(const chess::Position& position) const {
    return network_ != nullptr ? network_->evaluate(position)
                               : evaluate_classical(position);
}

nnue::Accumulator Evaluator::make_accumulator() const noexcept {
    return network_ != nullptr ? nnue::Accumulator(network_)
                               : nnue::Accumulator{};
}

}  // namespace eval
