#include "eval/evaluator.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <exception>
#include <thread>
#include <utility>

namespace eval {

namespace {

Score search_score(const nnue::NnueNetwork& network, float raw) {
    return nnue_centipawns(raw / network.parameters().output_scale);
}

}  // namespace

Score nnue_centipawns(float normalized) noexcept {
    constexpr double kTeacherTemperatureCp = 400.0;
    if (!(normalized < 1.0F)) {
        return kNormalEvaluationLimit;
    }
    if (!(normalized > -1.0F)) {
        return -kNormalEvaluationLimit;
    }
    const double centipawns =
        2.0 * kTeacherTemperatureCp * std::atanh(static_cast<double>(normalized));
    const double limit = static_cast<double>(kNormalEvaluationLimit);
    return static_cast<Score>(std::lround(std::clamp(centipawns, -limit, limit)));
}

Evaluator::Evaluator(
    std::shared_ptr<const nnue::NnueNetwork> network) noexcept
    : network_(std::move(network)) {}

Evaluator::Evaluator(const Evaluator& other) noexcept
    : network_(other.network_) {
    copy_failure_state(other);
}

Evaluator::Evaluator(Evaluator&& other) noexcept
    : network_(std::move(other.network_)) {
    copy_failure_state(other);
    other.reset_failure_state();
    ++other.generation_;
}

Evaluator& Evaluator::operator=(const Evaluator& other) noexcept {
    if (this != &other) {
        network_ = other.network_;
        copy_failure_state(other);
        ++generation_;
    }
    return *this;
}

Evaluator& Evaluator::operator=(Evaluator&& other) noexcept {
    if (this != &other) {
        network_ = std::move(other.network_);
        copy_failure_state(other);
        other.reset_failure_state();
        ++generation_;
        ++other.generation_;
    }
    return *this;
}

void Evaluator::set_nnue(
    std::shared_ptr<const nnue::NnueNetwork> network) noexcept {
    network_ = std::move(network);
    reset_failure_state();
    ++generation_;
}

void Evaluator::clear_nnue() noexcept {
    network_.reset();
    reset_failure_state();
    ++generation_;
}

bool Evaluator::uses_nnue() const noexcept {
    return static_cast<bool>(network_);
}

std::uint64_t Evaluator::network_revision() const noexcept {
    return network_ == nullptr ? 0U : network_->revision();
}

bool Evaluator::nnue_failed() const noexcept {
    return network_ != nullptr && failed_.load(std::memory_order_acquire);
}

std::uint64_t Evaluator::fallback_count() const noexcept {
    return network_ == nullptr
               ? 0U
               : fallback_count_.load(std::memory_order_relaxed);
}

const char* Evaluator::active_backend() const noexcept {
    if (network_ == nullptr) {
        return "classical";
    }
    return nnue_failed() ? "classical_fallback" : "nnue";
}

std::string Evaluator::failure_reason() const {
    if (!nnue_failed()) {
        return {};
    }
    return std::string(failure_reason_.data());
}

void Evaluator::copy_failure_state(const Evaluator& other) noexcept {
    failure_reason_ = other.failure_reason_;
    fallback_count_.store(other.fallback_count_.load(std::memory_order_relaxed),
                          std::memory_order_relaxed);
    const bool failed = other.failed_.load(std::memory_order_acquire);
    failure_claimed_.store(failed, std::memory_order_relaxed);
    failed_.store(failed, std::memory_order_release);
}

void Evaluator::reset_failure_state() noexcept {
    failed_.store(false, std::memory_order_release);
    failure_claimed_.store(false, std::memory_order_relaxed);
    fallback_count_.store(0U, std::memory_order_relaxed);
    failure_reason_.fill('\0');
}

Score Evaluator::fallback(const chess::Position& position,
                          const char* reason) const {
    if (!failed_.load(std::memory_order_acquire)) {
        // Lazy SMP threads may fail at the same time: only the thread that
        // claims the failure writes the reason, before the release store, so
        // status readers see a complete string. The others wait for that
        // store, so the session never returns to NNUE after a fallback.
        bool expected = false;
        if (failure_claimed_.compare_exchange_strong(
                expected, true, std::memory_order_acq_rel)) {
            const auto length =
                std::min(std::strlen(reason), failure_reason_.size() - 1U);
            std::copy_n(reason, length, failure_reason_.begin());
            failure_reason_[length] = '\0';
            failed_.store(true, std::memory_order_release);
        } else {
            while (!failed_.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
        }
    }
    fallback_count_.fetch_add(1U, std::memory_order_relaxed);
    return evaluate_classical_fast(position);
}

Score Evaluator::evaluate_fast(const chess::Position& position) const {
    if (network_ == nullptr) {
        return evaluate_classical_fast(position);
    }
    if (failed_.load(std::memory_order_acquire)) {
        return fallback(position, "");
    }
    try {
        return search_score(*network_, network_->evaluate_float(position));
    } catch (const std::exception& exception) {
        return fallback(position, exception.what());
    }
}

Score Evaluator::evaluate_fast(const chess::Position& position,
                               const nnue::Accumulator* accumulator) const {
    if (network_ != nullptr && accumulator != nullptr &&
        !failed_.load(std::memory_order_acquire) &&
        accumulator->is_compatible(*network_)) {
        try {
            return search_score(*network_, network_->evaluate_float(
                                               *accumulator, position.side_to_move()));
        } catch (const std::exception& exception) {
            return fallback(position, exception.what());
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

Score Evaluator::evaluate_runtime_units(const chess::Position& position) const {
    if (const auto terminal = terminal_evaluation(position)) {
        return *terminal;
    }
    if (network_ == nullptr || failed_.load(std::memory_order_acquire)) {
        return evaluate_fast(position);
    }
    try {
        return network_->evaluate(position);
    } catch (const std::exception& exception) {
        return fallback(position, exception.what());
    }
}

nnue::Accumulator Evaluator::make_accumulator() const noexcept {
    return network_ != nullptr ? nnue::Accumulator(network_)
                               : nnue::Accumulator{};
}

}  // namespace eval
