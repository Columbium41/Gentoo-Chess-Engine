#include "nnue/accumulator.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <utility>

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

Accumulator::Accumulator(const NnueNetwork& network) noexcept
    : network_(&network), network_identity_(network.identity_),
      accumulator_size_(network.parameters_.accumulator_size) {}

Accumulator::Accumulator(std::shared_ptr<const NnueNetwork> network) noexcept
    : network_(network.get()), network_owner_(std::move(network)),
      accumulator_size_(network_ == nullptr
                            ? kDefaultAccumulatorSize
                            : network_->parameters_.accumulator_size) {
    if (network_ != nullptr) {
        network_identity_ = network_->identity_;
    }
}

void Accumulator::require_live_network() const {
    if (network_ == nullptr || network_identity_.expired()) {
        throw std::logic_error("NNUE accumulator has no live network");
    }
}

bool Accumulator::is_compatible(const NnueNetwork& network) const noexcept {
    const auto identity = network_identity_.lock();
    return identity != nullptr && identity == network.identity_;
}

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

void Accumulator::compute_perspective(std::size_t perspective,
                                      const FeatureList& features,
                                      float* out) const {
    if (network_ == nullptr) {
        std::fill_n(out, accumulator_size_, 0.0F);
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
    const auto size = parameters.accumulator_size;
    assert(bias.size() == size && size == accumulator_size_);
    std::copy_n(bias.begin(), size, out);
    for (std::size_t index = 0; index < features.size; ++index) {
        const auto feature = features.indices[index];
        validate_feature_index(parameters, feature);
        const float* row = transformer.data() +
                           static_cast<std::size_t>(feature) * size;
        for (std::size_t channel = 0; channel < size; ++channel) {
            out[channel] += row[channel];
        }
    }
}

void Accumulator::rebuild_perspective(std::size_t perspective,
                                      const FeatureList& features) {
    current_features()[perspective] = features;
    compute_perspective(perspective, features, current_values(perspective));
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
    const auto size = parameters.accumulator_size;
    const float* row =
        transformer.data() + static_cast<std::size_t>(index) * size;
    float* values = current_values(perspective);
    if (sign > 0.0F) {
        for (std::size_t channel = 0; channel < size; ++channel) {
            values[channel] += row[channel];
        }
    } else {
        for (std::size_t channel = 0; channel < size; ++channel) {
            values[channel] -= row[channel];
        }
    }
}

void Accumulator::add_feature(std::size_t perspective, FeatureIndex index) {
    auto& features = current_features()[perspective];
    const auto end = features.indices.begin() +
                     static_cast<std::ptrdiff_t>(features.size);
    const auto insertion = std::lower_bound(features.indices.begin(), end, index);
    assert(insertion == end || *insertion != index);
    assert(features.size < features.indices.size());
    std::move_backward(insertion, end, end + 1);
    *insertion = index;
    ++features.size;
    add_transformer_row(perspective, index, 1.0F);
}

void Accumulator::remove_feature(std::size_t perspective, FeatureIndex index) {
    auto& features = current_features()[perspective];
    const auto end = features.indices.begin() +
                     static_cast<std::ptrdiff_t>(features.size);
    const auto removal = std::lower_bound(features.indices.begin(), end, index);
    assert(removal != end && *removal == index);
    std::move(removal + 1, end, removal);
    --features.size;
    add_transformer_row(perspective, index, -1.0F);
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

void Accumulator::reserve_snapshots(std::size_t count) {
    stack_features_.reserve(count);
    stack_values_.reserve(count * 2U * accumulator_size_);
}

void Accumulator::rebuild(const chess::Position& position) {
    require_live_network();
    depth_ = 0;
    if (stack_features_.capacity() == 0U) {
        reserve_snapshots(kDefaultSnapshotCapacity);
    }
    for (const auto perspective : {chess::Color::White, chess::Color::Black}) {
        const auto index = perspective_index(perspective);
        rebuild_perspective(index, collect_features(position, perspective));
    }
}

void Accumulator::update(const chess::Position& before, chess::Move move,
                         const chess::Position& after) {
    require_live_network();
    (void)move;
    for (const auto perspective : {chess::Color::White, chess::Color::Black}) {
        const auto index = perspective_index(perspective);
        const auto before_features = collect_features(before, perspective);
        const auto after_features = collect_features(after, perspective);

        // An uninitialized or stale accumulator is made usable before the
        // sparse delta is applied. Normal search callers keep it synchronized.
        if (!same_features(current_features()[index], before_features)) {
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
        current_features()[index] = after_features;
    }
}

void Accumulator::update(const chess::Position& after, chess::Move move,
                         const chess::StateInfo& state) {
    require_live_network();
    const auto width = 2U * accumulator_size_;
    if (depth_ == stack_features_.size()) {
        // First visit to this depth; allocates only beyond the reserved
        // capacity, which search never exceeds.
        stack_features_.emplace_back();
        stack_values_.resize(stack_values_.size() + width);
    }
    // Pointers are taken after any growth above.
    stack_features_[depth_] = current_features();
    std::copy_n(current_values(0), width,
                stack_values_.data() + depth_ * width);
    ++depth_;
    apply_move(after, move, state, false);
}

void Accumulator::restore(const chess::Position& before, chess::Move move,
                          const chess::StateInfo& state) {
    require_live_network();
    if (depth_ > 0U) {
        // Exact: return to the parent state the matching update kept.
        --depth_;
        return;
    }
    // No matching StateInfo update (e.g. after the Position-pair overload):
    // apply the reverse delta.
    apply_move(before, move, state, true);
}

void Accumulator::apply_move(const chess::Position& position,
                             chess::Move move,
                             const chess::StateInfo& state, bool reverse) {
    const auto moving_color = chess::piece_color(state.moving_piece);
    const auto moving_type = chess::piece_type(state.moving_piece);
    const auto moved_piece = move.flag == chess::MoveFlag::Promotion
                                 ? chess::make_piece(moving_color, move.promotion)
                                 : state.moving_piece;

    for (const auto perspective : {chess::Color::White, chess::Color::Black}) {
        const auto index = perspective_index(perspective);
        if (moving_type == chess::PieceType::King &&
            moving_color == perspective) {
            rebuild_perspective(index, collect_features(position, perspective));
            continue;
        }

        const auto feature_for = [&](chess::Piece piece, chess::Square square) {
            const auto oriented_square = perspective == chess::Color::White
                                             ? square
                                             : mirror_rank(square);
            const auto oriented_king = perspective == chess::Color::White
                                          ? current_features()[index].king_square
                                          : mirror_rank(current_features()[index].king_square);
            const auto relative_color = chess::piece_color(piece) == perspective
                                            ? 0
                                            : 1;
            return feature_index(oriented_king, relative_color,
                                 chess::piece_type(piece), oriented_square);
        };

        if (moving_type != chess::PieceType::King) {
            if (reverse) {
                remove_feature(index, feature_for(moved_piece, move.to));
                add_feature(index, feature_for(state.moving_piece, move.from));
            } else {
                remove_feature(index,
                               feature_for(state.moving_piece, move.from));
                add_feature(index, feature_for(moved_piece, move.to));
            }
        }
        if (state.captured_piece != chess::Piece::Empty) {
            if (reverse) {
                add_feature(index, feature_for(state.captured_piece,
                                               state.captured_square));
            } else {
                remove_feature(index, feature_for(state.captured_piece,
                                                  state.captured_square));
            }
        }
        if (move.flag == chess::MoveFlag::Castle) {
            const auto rank = moving_color == chess::Color::White ? 0U : 7U;
            const auto rook_from = chess::make_square(
                chess::file_of(move.to) == 6U ? 7U : 0U,
                static_cast<std::uint8_t>(rank));
            const auto rook_to = chess::make_square(
                chess::file_of(move.to) == 6U ? 5U : 3U,
                static_cast<std::uint8_t>(rank));
            const auto rook = chess::make_piece(moving_color,
                                                 chess::PieceType::Rook);
            if (reverse) {
                remove_feature(index, feature_for(rook, rook_to));
                add_feature(index, feature_for(rook, rook_from));
            } else {
                remove_feature(index, feature_for(rook, rook_from));
                add_feature(index, feature_for(rook, rook_to));
            }
        }
    }
}

bool Accumulator::equals_rebuild(const chess::Position& position) const {
    if (network_ == nullptr || network_identity_.expired()) {
        return false;
    }
    // Computed into locals rather than a copied Accumulator so the check
    // never copies the snapshot stack.
    std::array<float, kMaxAccumulatorSize> rebuilt_values{};
    for (const auto perspective : {chess::Color::White, chess::Color::Black}) {
        const auto index = perspective_index(perspective);
        const auto rebuilt_features = collect_features(position, perspective);
        if (!same_features(current_features()[index], rebuilt_features)) {
            return false;
        }
        compute_perspective(index, rebuilt_features, rebuilt_values.data());
        const float* values = current_values(index);
        for (std::size_t channel = 0;
             channel < network_->parameters().accumulator_size; ++channel) {
            if (std::fabs(values[channel] - rebuilt_values[channel]) >
                kAccumulatorTolerance) {
                return false;
            }
        }
    }
    return true;
}

std::span<const float> Accumulator::values(chess::Color color) const noexcept {
    return std::span<const float>(current_values(perspective_index(color)),
                                  accumulator_size_);
}

std::span<const FeatureIndex> Accumulator::features(
    chess::Color color) const noexcept {
    const auto& list = current_features()[perspective_index(color)];
    return std::span<const FeatureIndex>(list.indices.data(), list.size);
}

}  // namespace nnue
