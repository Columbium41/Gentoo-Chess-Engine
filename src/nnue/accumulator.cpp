#include "nnue/accumulator.hpp"

#include <algorithm>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <utility>

#include "nnue/integer_network.hpp"
#include "nnue/simd.hpp"
#include "nnue/v3.hpp"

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

void insert_feature(FeatureList& features, FeatureIndex index) noexcept {
    const auto end = features.indices.begin() +
                     static_cast<std::ptrdiff_t>(features.size);
    const auto insertion = std::lower_bound(features.indices.begin(), end, index);
    assert(insertion == end || *insertion != index);
    assert(features.size < features.indices.size());
    std::move_backward(insertion, end, end + 1);
    *insertion = index;
    ++features.size;
}

void erase_feature(FeatureList& features, FeatureIndex index) noexcept {
    const auto end = features.indices.begin() +
                     static_cast<std::ptrdiff_t>(features.size);
    const auto removal = std::lower_bound(features.indices.begin(), end, index);
    assert(removal != end && *removal == index);
    std::move(removal + 1, end, removal);
    --features.size;
}

// Row kernels. T is the accumulator value type (float or int32) and R the
// row type (float or int16). Each output element applies its operations in
// the listed order, so the float kernels give exactly the result of copying
// the parent and then applying the rows one pass at a time; integer sums are
// exact in any order. Fixed-shape loops over contiguous arrays vectorize.
template <class T, class R>
void add_row(T* values, const R* row, std::size_t size) noexcept {
    for (std::size_t channel = 0; channel < size; ++channel) {
        values[channel] += row[channel];
    }
}

template <class T, class R>
void sub_row(T* values, const R* row, std::size_t size) noexcept {
    for (std::size_t channel = 0; channel < size; ++channel) {
        values[channel] -= row[channel];
    }
}

template <class T, class R>
void copy_add(T* out, const T* in, const R* row, std::size_t size) noexcept {
    for (std::size_t channel = 0; channel < size; ++channel) {
        out[channel] = in[channel] + row[channel];
    }
}

template <class T, class R>
void copy_sub(T* out, const T* in, const R* row, std::size_t size) noexcept {
    for (std::size_t channel = 0; channel < size; ++channel) {
        out[channel] = in[channel] - row[channel];
    }
}

template <class T, class R>
void copy_sub_add(T* out, const T* in, const R* sub, const R* add,
                  std::size_t size) noexcept {
    for (std::size_t channel = 0; channel < size; ++channel) {
        out[channel] = in[channel] - sub[channel] + add[channel];
    }
}

template <class T, class R>
void copy_sub_add_sub(T* out, const T* in, const R* sub, const R* add,
                      const R* sub2, std::size_t size) noexcept {
    for (std::size_t channel = 0; channel < size; ++channel) {
        out[channel] = in[channel] - sub[channel] + add[channel] - sub2[channel];
    }
}

// feature_index without argument checks, for callers whose king square,
// relative color, piece type (pawn..queen) and square are valid by
// construction.
FeatureIndex halfkp_index(chess::Square oriented_king, int relative_color,
                          chess::PieceType piece_type,
                          chess::Square oriented_square) noexcept {
    return static_cast<FeatureIndex>(
        static_cast<std::size_t>(oriented_king) * (2U * 5U * 64U) +
        static_cast<std::size_t>(relative_color) * (5U * 64U) +
        (static_cast<std::size_t>(piece_type) - 1U) * 64U +
        static_cast<std::size_t>(oriented_square));
}

// popcount(occupied) - 2: the non-king pieces of a position with both kings.
std::uint8_t count_non_king_pieces(const chess::Position& position) noexcept {
    const auto pieces = std::popcount(position.occupancy());
    return static_cast<std::uint8_t>(pieces >= 2 ? pieces - 2 : 0);
}

// Most feature deltas of one move for one perspective: a promotion capture
// removes two features and adds one; castling moves the rook only (the king
// move rebuilds its own perspective).
constexpr std::size_t kMaxDelta = 4;

// sq ^ 56 and sq ^ 7 applied to every square of a bitboard.
constexpr chess::Bitboard flip_vertical(chess::Bitboard board) noexcept {
    board = ((board >> 8U) & 0x00FF00FF00FF00FFULL) |
            ((board & 0x00FF00FF00FF00FFULL) << 8U);
    board = ((board >> 16U) & 0x0000FFFF0000FFFFULL) |
            ((board & 0x0000FFFF0000FFFFULL) << 16U);
    return (board >> 32U) | (board << 32U);
}

constexpr chess::Bitboard mirror_horizontal(chess::Bitboard board) noexcept {
    board = ((board >> 1U) & 0x5555555555555555ULL) |
            ((board & 0x5555555555555555ULL) << 1U);
    board = ((board >> 2U) & 0x3333333333333333ULL) |
            ((board & 0x3333333333333333ULL) << 2U);
    return ((board >> 4U) & 0x0F0F0F0F0F0F0F0FULL) |
           ((board & 0x0F0F0F0F0F0F0F0FULL) << 4U);
}

static_assert(flip_vertical(1ULL) == (1ULL << 56U));
static_assert(mirror_horizontal(1ULL << 9U) == (1ULL << 14U));

}  // namespace

Accumulator::Accumulator(const NnueNetwork& network) noexcept
    : network_(&network), integer_(network.integer_.get()),
      v3_(network.v3_.get()), network_identity_(network.identity_),
      accumulator_size_(network.parameters_.accumulator_size) {}

Accumulator::Accumulator(std::shared_ptr<const NnueNetwork> network) noexcept
    : network_(network.get()),
      integer_(network_ == nullptr ? nullptr : network_->integer_.get()),
      v3_(network_ == nullptr ? nullptr : network_->v3_.get()),
      network_owner_(std::move(network)),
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

template <class T>
void Accumulator::compute_perspective(std::size_t perspective,
                                      const FeatureList& features,
                                      T* out) const {
    if (network_ == nullptr) {
        std::fill_n(out, accumulator_size_, T{});
        return;
    }

    const auto& parameters = network_->parameters();
    const auto size = parameters.accumulator_size;
    assert(size == accumulator_size_);
    if constexpr (std::is_same_v<T, float>) {
        const auto& bias = perspective == chess::color_index(chess::Color::White)
                               ? parameters.white_bias
                               : parameters.black_bias;
        const auto& transformer =
            perspective == chess::color_index(chess::Color::White)
                ? parameters.white_transformer
                : parameters.black_transformer;
        assert(bias.size() == size);
        std::copy_n(bias.begin(), size, out);
        for (std::size_t index = 0; index < features.size; ++index) {
            const auto feature = features.indices[index];
            validate_feature_index(parameters, feature);
            add_row(out,
                    transformer.data() +
                        static_cast<std::size_t>(feature) * size,
                    size);
        }
    } else {
        assert(integer_ != nullptr);
        const std::int16_t* bias = integer_->bias[perspective].data();
        const std::int16_t* transformer =
            integer_->transformer[perspective].data();
        std::copy_n(bias, size, out);
#if CHESS_NNUE_SIMD_KERNELS
        std::array<const std::int16_t*, kMaxActiveFeatures> rows;
        for (std::size_t index = 0; index < features.size; ++index) {
            const auto feature = features.indices[index];
            validate_feature_index(parameters, feature);
            rows[index] = transformer + static_cast<std::size_t>(feature) * size;
        }
        simd::update_rows(out, out, nullptr, 0U, rows.data(), features.size,
                          size);
#else
        for (std::size_t index = 0; index < features.size; ++index) {
            const auto feature = features.indices[index];
            validate_feature_index(parameters, feature);
            add_row(out, transformer + static_cast<std::size_t>(feature) * size,
                    size);
        }
#endif
    }
}

void Accumulator::rebuild_perspective(std::size_t perspective,
                                      const FeatureList& features) {
    current_kings()[perspective] = features.king_square;
    if (depth_ == 0U) {
        root_features_[perspective] = features;
    }
    if (integer_ != nullptr) {
        compute_perspective(perspective, features,
                            current_values<std::int32_t>(perspective));
    } else {
        compute_perspective(perspective, features,
                            current_values<float>(perspective));
    }
}

void Accumulator::add_transformer_row(std::size_t perspective,
                                      FeatureIndex index, float sign) {
    if (network_ == nullptr) {
        return;
    }
    const auto& parameters = network_->parameters();
    validate_feature_index(parameters, index);
    const auto size = parameters.accumulator_size;
    const auto offset = static_cast<std::size_t>(index) * size;
    if (integer_ != nullptr) {
        const std::int16_t* row =
            integer_->transformer[perspective].data() + offset;
        auto* values = current_values<std::int32_t>(perspective);
        if (sign > 0.0F) {
            add_row(values, row, size);
        } else {
            sub_row(values, row, size);
        }
        return;
    }
    const auto& transformer =
        perspective == chess::color_index(chess::Color::White)
            ? parameters.white_transformer
            : parameters.black_transformer;
    const float* row = transformer.data() + offset;
    float* values = current_values<float>(perspective);
    if (sign > 0.0F) {
        add_row(values, row, size);
    } else {
        sub_row(values, row, size);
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

void Accumulator::reserve_snapshots(std::size_t count) {
    stack_kings_.reserve(count);
    stack_pieces_.reserve(count);
    if (v3_ != nullptr) {
        v3_values_.reserve((count + 1U) * 2U * accumulator_size_);
        v3_ensure_slots(0U);
        if (v3_cache_planes_.empty()) {
            const auto slots = 2U * v3::kKingBuckets;
            v3_cache_values_.resize(slots * accumulator_size_);
            v3_cache_planes_.assign(slots, V3Planes{});
            for (std::size_t slot = 0; slot < slots; ++slot) {
                std::copy_n(v3_->ft_bias.data(), accumulator_size_,
                            v3_cache_values_.data() + slot * accumulator_size_);
            }
        }
        return;
    }
    if (integer_ != nullptr) {
        stack_integers_.reserve(count * 2U * accumulator_size_);
    } else {
        stack_values_.reserve(count * 2U * accumulator_size_);
    }
    allocate_refresh_cache();
}

void Accumulator::allocate_refresh_cache() {
    if (integer_ == nullptr || network_ == nullptr ||
        network_->parameters().feature_count != kFeatureCount ||
        !refresh_pieces_.empty()) {
        return;
    }
    const auto size = accumulator_size_;
    refresh_values_.resize(kRefreshSlots * size);
    refresh_pieces_.assign(kRefreshSlots, RefreshPieces{});
    for (std::size_t slot = 0; slot < kRefreshSlots; ++slot) {
        std::copy_n(integer_->bias[slot / 64U].data(), size,
                    refresh_values_.data() + slot * size);
    }
}

// Refreshes `perspective` for its king square in `position`: from the
// refresh cache when allocated (the result equals compute_perspective, as
// both are exact integer sums of the same rows), else by a full rebuild.
void Accumulator::refresh_perspective(std::size_t perspective,
                                      const chess::Position& position) {
    if (refresh_pieces_.empty()) {
        rebuild_perspective(perspective,
                            collect_features(position,
                                             perspective == 0U
                                                 ? chess::Color::White
                                                 : chess::Color::Black));
        return;
    }
    const auto color =
        perspective == 0U ? chess::Color::White : chess::Color::Black;
    const auto king_board = position.pieces(color, chess::PieceType::King);
    if (king_board == 0U) {
        throw std::invalid_argument(
            "NNUE position has no king for a perspective");
    }
    const auto king = static_cast<chess::Square>(std::countr_zero(king_board));
    current_kings()[perspective] = king;
    const auto oriented_king = color == chess::Color::White ? king
                                                            : mirror_rank(king);
    const auto size = accumulator_size_;
    const auto slot = perspective * 64U + king;
    std::int32_t* cached = refresh_values_.data() + slot * size;
    auto& pieces = refresh_pieces_[slot];
    const std::int16_t* transformer = integer_->transformer[perspective].data();
    const auto row = [&](chess::Bitboard square_bit, int relative_color,
                         chess::PieceType type) {
        auto square =
            static_cast<chess::Square>(std::countr_zero(square_bit));
        if (color == chess::Color::Black) {
            square = mirror_rank(square);
        }
        return transformer +
               static_cast<std::size_t>(halfkp_index(
                   oriented_king, relative_color, type, square)) *
                   size;
    };
    std::size_t board = 0;
#if CHESS_NNUE_SIMD_KERNELS
    // The differing rows are collected and applied in one pass. A position
    // has at most 62 non-king pieces, so neither list exceeds 64 entries.
    std::array<const std::int16_t*, kMaxActiveFeatures> removed_rows;
    std::array<const std::int16_t*, kMaxActiveFeatures> added_rows;
    std::size_t removed_count = 0;
    std::size_t added_count = 0;
    const auto remove_row = [&](const std::int16_t* weights) {
        removed_rows[removed_count++] = weights;
    };
    const auto add_cached_row = [&](const std::int16_t* weights) {
        added_rows[added_count++] = weights;
    };
#else
    const auto remove_row = [&](const std::int16_t* weights) {
        sub_row(cached, weights, size);
    };
    const auto add_cached_row = [&](const std::int16_t* weights) {
        add_row(cached, weights, size);
    };
#endif
    for (const auto piece_color : {chess::Color::White, chess::Color::Black}) {
        const int relative_color = piece_color == color ? 0 : 1;
        for (auto type = chess::PieceType::Pawn;
             type <= chess::PieceType::Queen;
             type = static_cast<chess::PieceType>(
                 static_cast<int>(type) + 1),
                  ++board) {
            const auto now = position.pieces(piece_color, type);
            for (auto removed = pieces[board] & ~now; removed != 0U;
                 removed &= removed - 1U) {
                remove_row(row(removed, relative_color, type));
            }
            for (auto added = now & ~pieces[board]; added != 0U;
                 added &= added - 1U) {
                add_cached_row(row(added, relative_color, type));
            }
            pieces[board] = now;
        }
    }
    auto* values = current_values<std::int32_t>(perspective);
#if CHESS_NNUE_SIMD_KERNELS
    simd::update_rows(values, cached, removed_rows.data(), removed_count,
                      added_rows.data(), added_count, size);
    std::copy_n(values, size, cached);
#else
    std::copy_n(cached, size, values);
#endif
}

void Accumulator::rebuild(const chess::Position& position) {
    require_live_network();
    if (stack_kings_.capacity() == 0U) {
        reserve_snapshots(kDefaultSnapshotCapacity);
    }
    rebuild_unreserved(position);
}

void Accumulator::rebuild_unreserved(const chess::Position& position) {
    require_live_network();
    depth_ = 0;
    if (v3_ != nullptr) {
        v3_refresh_root(position);
        return;
    }
    root_pieces_ = count_non_king_pieces(position);
    for (const auto perspective : {chess::Color::White, chess::Color::Black}) {
        const auto index = perspective_index(perspective);
        rebuild_perspective(index, collect_features(position, perspective));
    }
}

void Accumulator::update(const chess::Position& before, chess::Move move,
                         const chess::Position& after) {
    require_live_network();
    (void)move;
    if (v3_ != nullptr) {
        // No feature lists to diff against: refresh both perspectives.
        v3_refresh_root(after);
        return;
    }
    current_pieces() = count_non_king_pieces(after);
    if (depth_ > 0U) {
        // Stack slots keep no feature lists to diff against: rebuild.
        for (const auto perspective :
             {chess::Color::White, chess::Color::Black}) {
            rebuild_perspective(perspective_index(perspective),
                                collect_features(after, perspective));
        }
        return;
    }
    for (const auto perspective : {chess::Color::White, chess::Color::Black}) {
        const auto index = perspective_index(perspective);
        const auto before_features = collect_features(before, perspective);
        const auto after_features = collect_features(after, perspective);

        // An uninitialized or stale accumulator is made usable before the
        // sparse delta is applied. Normal search callers keep it synchronized.
        if (!same_features(root_features_[index], before_features)) {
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
        root_features_[index] = after_features;
    }
}

void Accumulator::update(const chess::Position& after, chess::Move move,
                         const chess::StateInfo& state) {
    require_live_network();
    const auto width = 2U * accumulator_size_;
    if (depth_ == stack_kings_.size()) {
        // First visit to this depth; allocates only beyond the reserved
        // capacity, which search never exceeds.
        stack_kings_.emplace_back();
        stack_pieces_.emplace_back();
        if (v3_ != nullptr) {
            v3_ensure_slots(depth_ + 1U);
        } else if (integer_ != nullptr) {
            stack_integers_.resize(stack_integers_.size() + width);
        } else {
            stack_values_.resize(stack_values_.size() + width);
        }
    }
    // The child slot starts from the parent's king squares; its values are
    // written from the parent's values plus the delta in apply_move.
    stack_kings_[depth_] = current_kings();
    stack_pieces_[depth_] = count_non_king_pieces(after);
    ++depth_;
    if (v3_ != nullptr) {
        v3_apply_move(after, move, state);
        return;
    }
    apply_move(after, move, state, false, true);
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
    // apply the reverse delta (v3: refresh from `before`).
    if (v3_ != nullptr) {
        (void)move;
        (void)state;
        v3_refresh_root(before);
        return;
    }
    root_pieces_ = count_non_king_pieces(before);
    apply_move(before, move, state, true, false);
}

template <class T>
void Accumulator::apply_delta(std::size_t perspective,
                              const FeatureIndex* indices, const bool* adds,
                              std::size_t count, bool from_parent) {
    const auto& parameters = network_->parameters();
    const auto size = accumulator_size_;
    using Row = std::conditional_t<std::is_same_v<T, float>, float,
                                   std::int16_t>;
    std::array<const Row*, kMaxDelta> rows{};
    for (std::size_t op = 0; op < count; ++op) {
        validate_feature_index(parameters, indices[op]);
        const auto offset = static_cast<std::size_t>(indices[op]) * size;
        if constexpr (std::is_same_v<T, float>) {
            rows[op] = (perspective == chess::color_index(chess::Color::White)
                            ? parameters.white_transformer
                            : parameters.black_transformer)
                           .data() +
                       offset;
        } else {
            rows[op] = integer_->transformer[perspective].data() + offset;
        }
    }

    T* out = current_values<T>(perspective);
#if CHESS_NNUE_SIMD_KERNELS
    if constexpr (!std::is_same_v<T, float>) {
        // One fused pass: out = source - removed rows + added rows.
        std::array<const Row*, kMaxDelta> subs{};
        std::array<const Row*, kMaxDelta> add_rows{};
        std::size_t sub_count = 0;
        std::size_t add_count = 0;
        for (std::size_t index = 0; index < count; ++index) {
            if (adds[index]) {
                add_rows[add_count++] = rows[index];
            } else {
                subs[sub_count++] = rows[index];
            }
        }
        const T* in =
            from_parent ? block<T>(depth_ - 1U) + perspective * size : out;
        simd::update_rows(out, in, subs.data(), sub_count, add_rows.data(),
                          add_count, size);
        return;
    }
#endif
    std::size_t op = 0;
    if (from_parent) {
        const T* in = block<T>(depth_ - 1U) + perspective * size;
        if (count >= 2U && !adds[0] && adds[1]) {
            if (count >= 3U && !adds[2]) {
                copy_sub_add_sub(out, in, rows[0], rows[1], rows[2], size);
                op = 3;
            } else {
                copy_sub_add(out, in, rows[0], rows[1], size);
                op = 2;
            }
        } else if (count >= 1U) {
            if (adds[0]) {
                copy_add(out, in, rows[0], size);
            } else {
                copy_sub(out, in, rows[0], size);
            }
            op = 1;
        } else {
            std::copy_n(in, size, out);
        }
    }
    for (; op < count; ++op) {
        if (adds[op]) {
            add_row(out, rows[op], size);
        } else {
            sub_row(out, rows[op], size);
        }
    }
}

void Accumulator::apply_move(const chess::Position& position,
                             chess::Move move,
                             const chess::StateInfo& state, bool reverse,
                             bool from_parent) {
    const auto moving_color = chess::piece_color(state.moving_piece);
    const auto moving_type = chess::piece_type(state.moving_piece);
    const auto moved_piece = move.flag == chess::MoveFlag::Promotion
                                 ? chess::make_piece(moving_color, move.promotion)
                                 : state.moving_piece;

    for (const auto perspective : {chess::Color::White, chess::Color::Black}) {
        const auto index = perspective_index(perspective);
        if (moving_type == chess::PieceType::King &&
            moving_color == perspective) {
            // The root keeps sorted feature lists, so it rebuilds them.
            if (depth_ == 0U) {
                rebuild_perspective(index,
                                    collect_features(position, perspective));
            } else {
                refresh_perspective(index, position);
            }
            continue;
        }

        const auto king = current_kings()[index];
        const auto oriented_king = perspective == chess::Color::White
                                       ? king
                                       : mirror_rank(king);
        const auto feature_for = [&](chess::Piece piece, chess::Square square) {
            const auto oriented_square = perspective == chess::Color::White
                                             ? square
                                             : mirror_rank(square);
            const auto relative_color = chess::piece_color(piece) == perspective
                                            ? 0
                                            : 1;
            return halfkp_index(oriented_king, relative_color,
                                chess::piece_type(piece), oriented_square);
        };

        // Root feature-list edits (snapshot-less restore only) happen here in
        // move order; the value rows are applied afterwards in the same
        // order.
        FeatureList* features = depth_ == 0U ? &root_features_[index] : nullptr;
        std::array<FeatureIndex, kMaxDelta> indices;
        std::array<bool, kMaxDelta> adds;
        std::size_t count = 0;
        const auto add = [&](FeatureIndex feature) {
            if (features != nullptr) {
                insert_feature(*features, feature);
            }
            indices[count] = feature;
            adds[count++] = true;
        };
        const auto remove = [&](FeatureIndex feature) {
            if (features != nullptr) {
                erase_feature(*features, feature);
            }
            indices[count] = feature;
            adds[count++] = false;
        };

        if (moving_type != chess::PieceType::King) {
            if (reverse) {
                remove(feature_for(moved_piece, move.to));
                add(feature_for(state.moving_piece, move.from));
            } else {
                remove(feature_for(state.moving_piece, move.from));
                add(feature_for(moved_piece, move.to));
            }
        }
        if (state.captured_piece != chess::Piece::Empty) {
            if (reverse) {
                add(feature_for(state.captured_piece, state.captured_square));
            } else {
                remove(feature_for(state.captured_piece,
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
                remove(feature_for(rook, rook_to));
                add(feature_for(rook, rook_from));
            } else {
                remove(feature_for(rook, rook_from));
                add(feature_for(rook, rook_to));
            }
        }

        if (integer_ != nullptr) {
            apply_delta<std::int32_t>(index, indices.data(), adds.data(), count,
                                      from_parent);
        } else {
            apply_delta<float>(index, indices.data(), adds.data(), count,
                               from_parent);
        }
    }
}

bool Accumulator::equals_rebuild(const chess::Position& position) const {
    if (network_ == nullptr || network_identity_.expired()) {
        return false;
    }
    if (non_king_pieces() != count_non_king_pieces(position)) {
        return false;
    }
    if (v3_ != nullptr) {
        return v3_equals_rebuild(position);
    }
    // Computed into locals rather than a copied Accumulator so the check
    // never copies the snapshot stack.
    std::array<float, kMaxAccumulatorSize> rebuilt_values{};
    std::array<std::int32_t, kMaxAccumulatorSize> rebuilt_integers{};
    for (const auto perspective : {chess::Color::White, chess::Color::Black}) {
        const auto index = perspective_index(perspective);
        const auto rebuilt_features = collect_features(position, perspective);
        if (current_kings()[index] != rebuilt_features.king_square ||
            (depth_ == 0U &&
             !same_features(root_features_[index], rebuilt_features))) {
            return false;
        }
        const auto size = network_->parameters().accumulator_size;
        if (integer_ != nullptr) {
            // Integer sums are exact: incremental must equal rebuild.
            compute_perspective(index, rebuilt_features,
                                rebuilt_integers.data());
            const auto* values = current_values<std::int32_t>(index);
            if (!std::equal(values, values + size, rebuilt_integers.begin())) {
                return false;
            }
            continue;
        }
        compute_perspective(index, rebuilt_features, rebuilt_values.data());
        const float* values = current_values<float>(index);
        for (std::size_t channel = 0; channel < size; ++channel) {
            if (std::fabs(values[channel] - rebuilt_values[channel]) >
                kAccumulatorTolerance) {
                return false;
            }
        }
    }
    return true;
}

std::span<const float> Accumulator::values(chess::Color color) const noexcept {
    if (integer_ != nullptr || v3_ != nullptr) {
        return {};
    }
    return std::span<const float>(
        current_values<float>(perspective_index(color)), accumulator_size_);
}

std::span<const std::int32_t> Accumulator::integer_values(
    chess::Color color) const noexcept {
    if (integer_ == nullptr) {
        return {};
    }
    return std::span<const std::int32_t>(
        current_values<std::int32_t>(perspective_index(color)),
        accumulator_size_);
}


std::span<const std::int16_t> Accumulator::v3_values(
    chess::Color color) const noexcept {
    if (v3_ == nullptr || v3_values_.empty()) {
        return {};
    }
    return std::span<const std::int16_t>(
        v3_current(perspective_index(color)), accumulator_size_);
}

void Accumulator::v3_ensure_slots(std::size_t depth) {
    const auto needed = (depth + 1U) * 2U * accumulator_size_;
    if (v3_values_.size() < needed) {
        v3_values_.resize(needed);
    }
}

// Refreshes both perspectives of the current snapshot from `position`
// (rebuild at depth 0, the Position-pair update, snapshot-less restore).
void Accumulator::v3_refresh_root(const chess::Position& position) {
    if (std::popcount(position.occupancy()) >
        static_cast<int>(v3::kMaxActiveFeatures)) {
        throw std::invalid_argument(
            "NNUE v3 position has more than 32 pieces");
    }
    v3_ensure_slots(depth_);
    current_pieces() = count_non_king_pieces(position);
    v3_refresh(0U, position);
    v3_refresh(1U, position);
}

// Refreshes `perspective` of the current snapshot for its king in
// `position`: from the king-bucket cache when allocated, else from scratch.
// Both are exact (wrapping int16 sums whose true values fit int16), so they
// give the same values.
void Accumulator::v3_refresh(std::size_t perspective,
                             const chess::Position& position) {
    const auto color =
        perspective == 0U ? chess::Color::White : chess::Color::Black;
    const auto king_board = position.pieces(color, chess::PieceType::King);
    if (king_board == 0U) {
        throw std::invalid_argument(
            "NNUE position has no king for a perspective");
    }
    const auto king = static_cast<chess::Square>(std::countr_zero(king_board));
    current_kings()[perspective] = king;
    std::int16_t* out = v3_current(perspective);
    if (v3_cache_planes_.empty()) {
        v3::refresh(*v3_, position, color, out);
        return;
    }

    const auto frame = v3::king_frame(color, king);
    const auto oriented = [&](chess::Bitboard board) {
        if (color == chess::Color::Black) {
            board = flip_vertical(board);
        }
        return frame.flip != 0U ? mirror_horizontal(board) : board;
    };
    V3Planes now{};
    const auto them = chess::opposite(color);
    for (auto type = chess::PieceType::Pawn; type <= chess::PieceType::Queen;
         type = static_cast<chess::PieceType>(static_cast<int>(type) + 1)) {
        const auto index = static_cast<std::size_t>(type) - 1U;
        now[index] = oriented(position.pieces(color, type));
        now[index + 5U] = oriented(position.pieces(them, type));
    }
    now[v3::kKingPlane] = oriented(
        position.pieces(chess::Color::White, chess::PieceType::King) |
        position.pieces(chess::Color::Black, chess::PieceType::King));

    const auto size = accumulator_size_;
    const auto slot = perspective * v3::kKingBuckets + frame.bucket;
    std::int16_t* cached = v3_cache_values_.data() + slot * size;
    auto& planes = v3_cache_planes_[slot];
    const std::int16_t* base =
        v3_->ft_weight.data() + frame.bucket * v3::kFeaturesPerBucket * size;
    // Entries and positions hold at most 32 pieces each.
    std::array<const std::int16_t*, kMaxActiveFeatures> removed_rows;
    std::array<const std::int16_t*, kMaxActiveFeatures> added_rows;
    std::size_t removed_count = 0;
    std::size_t added_count = 0;
    for (std::size_t plane = 0; plane < v3::kPlanes; ++plane) {
        for (auto removed = planes[plane] & ~now[plane]; removed != 0U;
             removed &= removed - 1U) {
            removed_rows[removed_count++] =
                base + (plane * 64U +
                        static_cast<std::size_t>(std::countr_zero(removed))) *
                           size;
        }
        for (auto added = now[plane] & ~planes[plane]; added != 0U;
             added &= added - 1U) {
            added_rows[added_count++] =
                base + (plane * 64U +
                        static_cast<std::size_t>(std::countr_zero(added))) *
                           size;
        }
    }
    planes = now;
    v3::update_rows(out, cached, removed_rows.data(), removed_count,
                    added_rows.data(), added_count, size);
    std::copy_n(out, size, cached);
}

// StateInfo update for v3 (the child slot is already pushed): the moving
// side's perspective refreshes on its own king move; every other change is
// an incremental delta from the parent, including the other king (plane 10).
void Accumulator::v3_apply_move(const chess::Position& position,
                                chess::Move move,
                                const chess::StateInfo& state) {
    const auto moving_color = chess::piece_color(state.moving_piece);
    const auto moving_type = chess::piece_type(state.moving_piece);
    const auto moved_piece = move.flag == chess::MoveFlag::Promotion
                                 ? chess::make_piece(moving_color, move.promotion)
                                 : state.moving_piece;
    const auto size = accumulator_size_;
    for (const auto perspective : {chess::Color::White, chess::Color::Black}) {
        const auto index = perspective_index(perspective);
        if (moving_type == chess::PieceType::King &&
            moving_color == perspective) {
            v3_refresh(index, position);
            continue;
        }
        const auto frame = v3::king_frame(perspective, current_kings()[index]);
        const auto row = [&](chess::Piece piece, chess::Square square) {
            return v3_->row(v3::feature_index(frame, perspective, piece, square));
        };
        std::array<const std::int16_t*, kMaxDelta> subs;
        std::array<const std::int16_t*, kMaxDelta> adds;
        std::size_t sub_count = 0;
        std::size_t add_count = 0;
        subs[sub_count++] = row(state.moving_piece, move.from);
        adds[add_count++] = row(moved_piece, move.to);
        if (state.captured_piece != chess::Piece::Empty) {
            subs[sub_count++] = row(state.captured_piece, state.captured_square);
        }
        if (move.flag == chess::MoveFlag::Castle) {
            const auto rank = moving_color == chess::Color::White ? 0U : 7U;
            const bool king_side = chess::file_of(move.to) == 6U;
            const auto rook = chess::make_piece(moving_color,
                                                chess::PieceType::Rook);
            subs[sub_count++] = row(
                rook, chess::make_square(king_side ? 7U : 0U,
                                         static_cast<std::uint8_t>(rank)));
            adds[add_count++] = row(
                rook, chess::make_square(king_side ? 5U : 3U,
                                         static_cast<std::uint8_t>(rank)));
        }
        const std::int16_t* parent =
            v3_values_.data() + ((depth_ - 1U) * 2U + index) * size;
        v3::update_rows(v3_current(index), parent, subs.data(), sub_count,
                        adds.data(), add_count, size);
    }
}

bool Accumulator::v3_equals_rebuild(const chess::Position& position) const {
    std::array<std::int16_t, v3::kMaxAccumulatorSize> rebuilt{};
    for (const auto perspective : {chess::Color::White, chess::Color::Black}) {
        const auto index = perspective_index(perspective);
        const auto king_board =
            position.pieces(perspective, chess::PieceType::King);
        if (king_board == 0U ||
            current_kings()[index] !=
                static_cast<chess::Square>(std::countr_zero(king_board))) {
            return false;
        }
        v3::refresh(*v3_, position, perspective, rebuilt.data());
        const auto* values = v3_current(index);
        if (!std::equal(values, values + accumulator_size_, rebuilt.begin())) {
            return false;
        }
    }
    return true;
}

}  // namespace nnue
