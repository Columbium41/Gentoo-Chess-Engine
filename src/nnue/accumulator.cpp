#include "nnue/accumulator.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace nnue {

namespace {

chess::Square mirror_rank(chess::Square square) noexcept {
    return static_cast<chess::Square>(square ^ 56U);
}

std::size_t perspective_index(chess::Color color) noexcept {
    return chess::color_index(color);
}

chess::Square find_king(const chess::Position& position,
                        chess::Color perspective) {
    for (chess::Square square = 0; square < 64U; ++square) {
        if (position.piece_at(square) ==
            chess::make_piece(perspective, chess::PieceType::King)) {
            return square;
        }
    }
    throw std::invalid_argument("NNUE position has no king for a perspective");
}

bool contains(const FeatureList& features, FeatureIndex index) noexcept {
    return std::find(features.indices.begin(),
                     features.indices.begin() +
                         static_cast<std::ptrdiff_t>(features.size),
                     index) !=
           features.indices.begin() +
               static_cast<std::ptrdiff_t>(features.size);
}

void validate_feature_index(const NetworkParameters& parameters,
                            FeatureIndex index) {
    if (static_cast<std::size_t>(index) >= parameters.feature_count) {
        throw std::out_of_range("NNUE feature index is outside the network");
    }
}

}  // namespace

FeatureIndex feature_index(chess::Square king_square, int relative_color,
                           chess::PieceType piece_type,
                           chess::Square piece_square) {
    if (king_square >= 64U || piece_square >= 64U) {
        throw std::invalid_argument("NNUE square is outside the board");
    }
    if (relative_color < 0 || relative_color > 1) {
        throw std::invalid_argument("NNUE relative color must be 0 or 1");
    }
    if (piece_type < chess::PieceType::Pawn ||
        piece_type > chess::PieceType::Queen) {
        throw std::invalid_argument("NNUE feature cannot contain this piece");
    }

    constexpr std::size_t features_per_king = 2U * 5U * 64U;
    const auto king_offset = static_cast<std::size_t>(king_square) *
                             features_per_king;
    const auto color_offset = static_cast<std::size_t>(relative_color) *
                              5U * 64U;
    const auto type_offset =
        (static_cast<std::size_t>(piece_type) - 1U) * 64U;
    return static_cast<FeatureIndex>(
        king_offset + color_offset + type_offset + piece_square);
}

FeatureList Accumulator::collect_features(const chess::Position& position,
                                          chess::Color perspective) {
    FeatureList result;
    result.king_square = find_king(position, perspective);
    const auto oriented_king = perspective == chess::Color::White
                                   ? result.king_square
                                   : mirror_rank(result.king_square);

    for (chess::Square square = 0; square < 64U; ++square) {
        const auto piece = position.piece_at(square);
        if (piece == chess::Piece::Empty ||
            chess::piece_type(piece) == chess::PieceType::King) {
            continue;
        }
        if (result.size == result.indices.size()) {
            throw std::invalid_argument("NNUE position has too many pieces");
        }

        const auto oriented_square = perspective == chess::Color::White
                                         ? square
                                         : mirror_rank(square);
        const auto relative_color =
            chess::piece_color(piece) == perspective ? 0 : 1;
        result.indices[result.size++] = feature_index(
            oriented_king, relative_color, chess::piece_type(piece),
            oriented_square);
    }

    std::sort(result.indices.begin(),
              result.indices.begin() +
                  static_cast<std::ptrdiff_t>(result.size));
    return result;
}

void Accumulator::rebuild_perspective(std::size_t perspective,
                                      const FeatureList& features) {
    features_[perspective] = features;
    values_[perspective].fill(0.0F);
    if (network_ == nullptr) {
        return;
    }

    const auto& parameters = network_->parameters();
    const auto& bias = perspective == chess::color_index(chess::Color::White)
                           ? parameters.white_bias
                           : parameters.black_bias;
    const auto& transformer =
        perspective == chess::color_index(chess::Color::White)
            ? parameters.white_transformer
            : parameters.black_transformer;
    assert(bias.size() == parameters.accumulator_size);
    for (std::size_t channel = 0; channel < parameters.accumulator_size;
         ++channel) {
        values_[perspective][channel] = bias[channel];
    }
    for (std::size_t index = 0; index < features.size; ++index) {
        const auto feature = features.indices[index];
        validate_feature_index(parameters, feature);
        const auto offset = static_cast<std::size_t>(feature) *
                             parameters.accumulator_size;
        for (std::size_t channel = 0; channel < parameters.accumulator_size;
             ++channel) {
            values_[perspective][channel] += transformer[offset + channel];
        }
    }
}

void Accumulator::add_transformer_row(std::size_t perspective,
                                      FeatureIndex index, float sign) {
    if (network_ == nullptr) {
        return;
    }
    const auto& parameters = network_->parameters();
    validate_feature_index(parameters, index);
    const auto& transformer =
        perspective == chess::color_index(chess::Color::White)
            ? parameters.white_transformer
            : parameters.black_transformer;
    const auto offset = static_cast<std::size_t>(index) *
                        parameters.accumulator_size;
    for (std::size_t channel = 0; channel < parameters.accumulator_size;
         ++channel) {
        values_[perspective][channel] += sign * transformer[offset + channel];
    }
}

bool Accumulator::same_features(const FeatureList& lhs,
                                const FeatureList& rhs) noexcept {
    if (lhs.size != rhs.size || lhs.king_square != rhs.king_square) {
        return false;
    }
    return std::equal(lhs.indices.begin(),
                      lhs.indices.begin() +
                          static_cast<std::ptrdiff_t>(lhs.size),
                      rhs.indices.begin());
}

void Accumulator::rebuild(const chess::Position& position) {
    for (const auto perspective : {chess::Color::White, chess::Color::Black}) {
        const auto index = perspective_index(perspective);
        rebuild_perspective(index, collect_features(position, perspective));
    }
}

void Accumulator::update(const chess::Position& before, chess::Move move,
                         const chess::Position& after) {
    (void)move;
    for (const auto perspective : {chess::Color::White, chess::Color::Black}) {
        const auto index = perspective_index(perspective);
        const auto before_features = collect_features(before, perspective);
        const auto after_features = collect_features(after, perspective);

        // An uninitialized or stale accumulator is made usable before the
        // sparse delta is applied. Normal search callers keep it synchronized.
        if (!same_features(features_[index], before_features)) {
            rebuild_perspective(index, before_features);
        }

        // A king move changes the king component of every HalfKP feature, so
        // rebuilding this perspective is the correct bounded fast path.
        if (before_features.king_square != after_features.king_square) {
            rebuild_perspective(index, after_features);
            continue;
        }

        for (std::size_t old_index = 0; old_index < before_features.size;
             ++old_index) {
            const auto feature = before_features.indices[old_index];
            if (!contains(after_features, feature)) {
                add_transformer_row(index, feature, -1.0F);
            }
        }
        for (std::size_t new_index = 0; new_index < after_features.size;
             ++new_index) {
            const auto feature = after_features.indices[new_index];
            if (!contains(before_features, feature)) {
                add_transformer_row(index, feature, 1.0F);
            }
        }
        features_[index] = after_features;
    }
}

bool Accumulator::equals_rebuild(const chess::Position& position) const {
    Accumulator rebuilt;
    if (network_ != nullptr) {
        rebuilt.network_ = network_;
    }
    rebuilt.rebuild(position);

    for (const auto perspective : {chess::Color::White, chess::Color::Black}) {
        const auto index = perspective_index(perspective);
        if (!same_features(features_[index], rebuilt.features_[index])) {
            return false;
        }
        if (network_ == nullptr) {
            continue;
        }
        for (std::size_t channel = 0;
             channel < network_->parameters().accumulator_size; ++channel) {
            if (std::fabs(values_[index][channel] -
                          rebuilt.values_[index][channel]) >
                kAccumulatorTolerance) {
                return false;
            }
        }
    }
    return true;
}

std::span<const float> Accumulator::values(chess::Color color) const noexcept {
    const auto size = network_ == nullptr
                          ? kAccumulatorSize
                          : network_->parameters().accumulator_size;
    return std::span<const float>(values_[perspective_index(color)].data(),
                                  size);
}

std::span<const FeatureIndex> Accumulator::features(
    chess::Color color) const noexcept {
    const auto& list = features_[perspective_index(color)];
    return std::span<const FeatureIndex>(list.indices.data(), list.size);
}

}  // namespace nnue
