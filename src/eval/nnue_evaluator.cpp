#include "eval/evaluator.hpp"

#include <exception>
#include <utility>

namespace eval {

Evaluator::Evaluator(
    std::shared_ptr<const nnue::NnueNetwork> network) noexcept
    : network_(std::move(network)) {}

Evaluator::Evaluator(const Evaluator& other) noexcept
    : network_(other.network_) {}

Evaluator::Evaluator(Evaluator&& other) noexcept
    : network_(std::move(other.network_)) {
    ++other.generation_;
}

Evaluator& Evaluator::operator=(const Evaluator& other) noexcept {
    if (this != &other) {
        network_ = other.network_;
        ++generation_;
    }
    return *this;
}

Evaluator& Evaluator::operator=(Evaluator&& other) noexcept {
    if (this != &other) {
        network_ = std::move(other.network_);
        ++generation_;
        ++other.generation_;
    }
    return *this;
}

void Evaluator::set_nnue(
    std::shared_ptr<const nnue::NnueNetwork> network) noexcept {
    network_ = std::move(network);
    ++generation_;
}

void Evaluator::clear_nnue() noexcept {
    network_.reset();
    ++generation_;
}

bool Evaluator::uses_nnue() const noexcept {
    return static_cast<bool>(network_);
}

Score Evaluator::evaluate_fast(const chess::Position& position) const {
    if (network_ == nullptr) {
        return evaluate_classical_fast(position);
    }
    try {
        return network_->evaluate(position);
    } catch (const std::exception&) {
        return evaluate_classical_fast(position);
    }
}

Score Evaluator::evaluate_fast(const chess::Position& position,
                               const nnue::Accumulator* accumulator) const {
    if (network_ != nullptr && accumulator != nullptr &&
        accumulator->is_compatible(*network_)) {
        try {
            return network_->evaluate(*accumulator, position.side_to_move());
        } catch (const std::exception&) {
            return evaluate_classical_fast(position);
        }
    }
    return evaluate_fast(position);
}

Score Evaluator::evaluate(const chess::Position& position) const {
    if (const auto terminal = terminal_evaluation(position)) {
        return *terminal;
    }
    return evaluate_fast(position);
}

nnue::Accumulator Evaluator::make_accumulator() const noexcept {
    return network_ != nullptr ? nnue::Accumulator(network_)
                               : nnue::Accumulator{};
}

}  // namespace eval
