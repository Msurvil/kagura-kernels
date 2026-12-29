// SPDX-License-Identifier: MIT
#pragma once

#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>

namespace tsb {

using index_t = std::int64_t;
inline constexpr std::size_t MAX_RANK = 8;
using Dimensions = std::array<index_t, MAX_RANK>;

enum class ErrorCode {
    None,
    RankExceeded,
    InvalidExtent,
    InvalidElementSize,
    InvalidOffset,
    InvalidAxis,
    InvalidIndex,
    InvalidStep,
    InvalidPermutation,
    NotSingleton,
    ShapeMismatch,
    IncompatibleBroadcast,
    NonContiguousReshape,
    Overflow
};

// Value access requires has_value(). The error state has no dynamic storage.
template<class T, class E = ErrorCode>
class [[nodiscard]] Expected {
    T data_{};
    E error_{};

public:
    constexpr Expected(const T& value) noexcept : data_(value) {}
    constexpr Expected(E error) noexcept : error_(error) { assert(error != E{}); }

    constexpr bool has_value() const noexcept { return error_ == E{}; }
    constexpr explicit operator bool() const noexcept { return has_value(); }
    constexpr E error() const noexcept { return error_; }
    constexpr T& value() & noexcept { assert(has_value()); return data_; }
    constexpr const T& value() const & noexcept { assert(has_value()); return data_; }
    constexpr T&& value() && noexcept { assert(has_value()); return std::move(data_); }
    constexpr T& operator*() & noexcept { return value(); }
    constexpr const T& operator*() const & noexcept { return value(); }
    constexpr T&& operator*() && noexcept { return std::move(*this).value(); }
    constexpr T* operator->() noexcept { return &value(); }
    constexpr const T* operator->() const noexcept { return &value(); }
};

// Used for extents, axis lists and coordinates. Preserve an excessive rank so
// that entry points can report it before indexing the fixed-size buffer.
struct Shape {
    std::size_t rank{};
    Dimensions dims{};

    constexpr Shape() noexcept = default;
    constexpr Shape(std::span<const index_t> values) noexcept : rank(values.size()) {
        if (rank <= MAX_RANK) {
            for (std::size_t i = 0; i < rank; ++i) dims[i] = values[i];
        }
    }
    constexpr Shape(std::initializer_list<index_t> values) noexcept
        : Shape(std::span<const index_t>(values.begin(), values.size())) {}
    template<std::size_t N>
    constexpr Shape(const std::array<index_t, N>& values) noexcept
        : Shape(std::span<const index_t>(values)) {}
    template<std::size_t N>
    constexpr Shape(const index_t (&values)[N]) noexcept
        : Shape(std::span<const index_t>(values)) {}

    constexpr index_t operator[](std::size_t i) const noexcept { return dims[i]; }
};

struct TensorLayout {
    std::size_t rank{};
    Dimensions shape{};
    Dimensions strides{};  // Signed bytes. Axis rank - 1 varies fastest in logical order.
    index_t byte_offset{};
    index_t elem_size{1};

    constexpr Shape extents() const noexcept {
        Shape s;
        s.rank = rank;
        s.dims = shape;
        return s;
    }
    constexpr Expected<index_t> numel() const noexcept;
    constexpr Expected<index_t> span_bytes() const noexcept;
    constexpr Expected<index_t> offset_bytes(const Shape& indices) const noexcept;
    constexpr Expected<index_t> element_offset(const Shape& indices) const noexcept;
    constexpr bool is_contiguous() const noexcept;
    constexpr bool is_broadcasted() const noexcept;

    constexpr Expected<TensorLayout> slice(index_t axis,
        std::optional<index_t> start = {}, std::optional<index_t> stop = {},
        index_t step = 1) const noexcept;
    constexpr Expected<TensorLayout> transpose(index_t ax0, index_t ax1) const noexcept;
    constexpr Expected<TensorLayout> permute(const Shape& order) const noexcept;
    constexpr Expected<TensorLayout> squeeze(std::optional<index_t> axis = {}) const noexcept;
    constexpr Expected<TensorLayout> unsqueeze(index_t axis) const noexcept;
    constexpr Expected<TensorLayout> reshape(Shape target) const noexcept;
    constexpr Expected<TensorLayout> broadcast_to(const Shape& target) const noexcept;
};

namespace detail {

constexpr bool add(index_t a, index_t b, index_t& result) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    return !__builtin_add_overflow(a, b, &result);
#else
    constexpr auto lo = std::numeric_limits<index_t>::min();
    constexpr auto hi = std::numeric_limits<index_t>::max();
    if ((b > 0 && a > hi - b) || (b < 0 && a < lo - b)) return false;
    result = a + b;
    return true;
#endif
}

constexpr bool mul(index_t a, index_t b, index_t& result) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    return !__builtin_mul_overflow(a, b, &result);
#else
    constexpr auto lo = std::numeric_limits<index_t>::min();
    constexpr auto hi = std::numeric_limits<index_t>::max();
    if (a > 0 && (b > hi / a || b < lo / a)) return false;
    if (a < 0 && ((b > 0 && a < lo / b) || (b < 0 && a < hi / b))) return false;
    result = a * b;
    return true;
#endif
}

constexpr Expected<index_t> count(std::size_t rank, const Dimensions& dims) noexcept {
    if (rank > MAX_RANK) return ErrorCode::RankExceeded;
    bool empty = false;
    for (std::size_t i = 0; i < rank; ++i) {
        if (dims[i] < 0) return ErrorCode::InvalidExtent;
        empty |= dims[i] == 0;
    }
    if (empty) return 0;
    index_t n = 1;
    for (std::size_t i = 0; i < rank; ++i) {
        if (!mul(n, dims[i], n)) return ErrorCode::Overflow;
    }
    return n;
}

constexpr Expected<std::size_t> axis_index(index_t axis, std::size_t rank) noexcept {
    if (axis < 0) axis += static_cast<index_t>(rank);
    if (axis < 0 || axis >= static_cast<index_t>(rank)) return ErrorCode::InvalidAxis;
    return static_cast<std::size_t>(axis);
}

} // namespace detail

constexpr Expected<index_t> TensorLayout::numel() const noexcept {
    return detail::count(rank, shape);
}

// Track both ends of the half-open byte interval relative to the storage base.
// Checking the extremes also proves that every intermediate coordinate fits.
constexpr Expected<index_t> TensorLayout::span_bytes() const noexcept {
    const auto n = numel();
    if (!n) return n.error();
    if (elem_size <= 0) return ErrorCode::InvalidElementSize;
    if (byte_offset < 0) return ErrorCode::InvalidOffset;
    if (*n == 0) return 0;
    index_t low = byte_offset, high = byte_offset;
    for (std::size_t i = 0; i < rank; ++i) {
        index_t delta;
        if (!detail::mul(shape[i] - 1, strides[i], delta)) return ErrorCode::Overflow;
        auto& end = delta < 0 ? low : high;
        if (!detail::add(end, delta, end)) return ErrorCode::Overflow;
        if (low < 0) return ErrorCode::InvalidOffset;
    }
    if (!detail::add(high, elem_size, high)) return ErrorCode::Overflow;
    return high - low;
}

constexpr Expected<index_t> TensorLayout::offset_bytes(const Shape& indices) const noexcept {
    if (auto valid = span_bytes(); !valid) return valid.error();
    if (indices.rank != rank) return ErrorCode::InvalidIndex;
    index_t offset = byte_offset;
    for (std::size_t i = 0; i < rank; ++i) {
        index_t k = indices[i];
        if (k < 0) k += shape[i];
        if (k < 0 || k >= shape[i]) return ErrorCode::InvalidIndex;
        index_t delta;
        if (!detail::mul(k, strides[i], delta) || !detail::add(offset, delta, offset))
            return ErrorCode::Overflow;
    }
    return offset;
}

constexpr Expected<index_t> TensorLayout::element_offset(const Shape& indices) const noexcept {
    const auto address = offset_bytes(indices);
    if (!address) return address.error();
    if (*address % elem_size != 0) return ErrorCode::InvalidOffset;
    return *address / elem_size;
}

constexpr Expected<TensorLayout> make_contiguous(const Shape& s, index_t elem_size) noexcept {
    const auto n = detail::count(s.rank, s.dims);
    if (!n) return n.error();
    if (elem_size <= 0) return ErrorCode::InvalidElementSize;
    TensorLayout out{s.rank, s.dims, {}, 0, elem_size};
    if (*n == 0) return out;
    index_t stride = elem_size;
    for (std::size_t i = s.rank; i-- > 0;) {
        out.strides[i] = stride;
        if (!detail::mul(stride, s[i], stride)) return ErrorCode::Overflow;
    }
    return out;
}

constexpr bool TensorLayout::is_contiguous() const noexcept {
    const auto span = span_bytes();
    if (!span) return false;
    if (*span == 0) return true;
    index_t stride = elem_size;
    for (std::size_t i = rank; i-- > 0;) {
        if (shape[i] > 1 && strides[i] != stride) return false;
        if (!detail::mul(stride, shape[i], stride)) return false;
    }
    return true;
}

constexpr bool TensorLayout::is_broadcasted() const noexcept {
    const auto span = span_bytes();
    if (!span || *span == 0) return false;
    for (std::size_t i = 0; i < rank; ++i) {
        if (shape[i] > 1 && strides[i] == 0) return true;
    }
    return false;
}

constexpr Expected<TensorLayout> TensorLayout::slice(index_t axis,
    std::optional<index_t> start, std::optional<index_t> stop, index_t step) const noexcept {
    const auto span = span_bytes();
    if (!span) return span.error();
    const auto ax = detail::axis_index(axis, rank);
    if (!ax) return ax.error();
    if (step == 0) return ErrorCode::InvalidStep;

    const auto i = *ax;
    const index_t n = shape[i];
    const bool reverse = step < 0;
    // The omitted stop for a reverse slice is before zero. An explicit -1
    // instead names the last element, just like any other negative index.
    const auto bound = [=](std::optional<index_t> arg, index_t fallback) {
        if (!arg) return fallback;
        index_t pos = *arg;
        if (pos < 0) pos += n;
        if (pos < 0) return reverse ? index_t{-1} : index_t{0};
        if (pos >= n) return reverse ? n - 1 : n;
        return pos;
    };
    const auto first = bound(start, reverse ? n - 1 : 0);
    const auto last = bound(stop, reverse ? -1 : n);
    const auto distance = reverse ? first - last : last - first;
    index_t length = 0;
    if (distance > 0) {
        // Use a negative dividend for a negative step. This handles INT64_MIN.
        length = 1 + (reverse ? 1 - distance : distance - 1) / step;
    }
    auto out = *this;
    out.shape[i] = length;
    if (!detail::mul(strides[i], step, out.strides[i])) return ErrorCode::Overflow;
    if (length && *span) {
        index_t delta;
        if (!detail::mul(first, strides[i], delta) ||
            !detail::add(byte_offset, delta, out.byte_offset)) return ErrorCode::Overflow;
    }
    return out;
}

constexpr Expected<TensorLayout> TensorLayout::transpose(index_t ax0, index_t ax1) const noexcept {
    if (auto valid = span_bytes(); !valid) return valid.error();
    const auto a = detail::axis_index(ax0, rank);
    const auto b = detail::axis_index(ax1, rank);
    if (!a || !b) return ErrorCode::InvalidAxis;
    auto out = *this;
    std::swap(out.shape[*a], out.shape[*b]);
    std::swap(out.strides[*a], out.strides[*b]);
    return out;
}

constexpr Expected<TensorLayout> TensorLayout::permute(const Shape& order) const noexcept {
    if (auto valid = span_bytes(); !valid) return valid.error();
    if (order.rank != rank) return ErrorCode::InvalidPermutation;
    auto out = *this;
    std::array<bool, MAX_RANK> seen{};
    for (std::size_t i = 0; i < rank; ++i) {
        const auto ax = detail::axis_index(order[i], rank);
        if (!ax || seen[*ax]) return ErrorCode::InvalidPermutation;
        seen[*ax] = true;
        out.shape[i] = shape[*ax];
        out.strides[i] = strides[*ax];
    }
    return out;
}

constexpr Expected<TensorLayout> TensorLayout::squeeze(std::optional<index_t> axis) const noexcept {
    if (auto valid = span_bytes(); !valid) return valid.error();
    std::size_t chosen = rank;
    if (axis) {
        const auto ax = detail::axis_index(*axis, rank);
        if (!ax) return ax.error();
        chosen = *ax;
        if (shape[chosen] != 1) return ErrorCode::NotSingleton;
    }
    TensorLayout out{0, {}, {}, byte_offset, elem_size};
    for (std::size_t i = 0; i < rank; ++i) {
        if (axis ? i == chosen : shape[i] == 1) continue;
        out.shape[out.rank] = shape[i];
        out.strides[out.rank++] = strides[i];
    }
    return out;
}

constexpr Expected<TensorLayout> TensorLayout::unsqueeze(index_t axis) const noexcept {
    if (auto valid = span_bytes(); !valid) return valid.error();
    if (rank == MAX_RANK) return ErrorCode::RankExceeded;
    const auto ax = detail::axis_index(axis, rank + 1);
    if (!ax) return ax.error();
    auto out = *this;
    for (std::size_t i = rank; i > *ax; --i) {
        out.shape[i] = shape[i - 1];
        out.strides[i] = strides[i - 1];
    }
    out.rank++;
    out.shape[*ax] = 1;
    // A singleton's stride never affects an address.
    if (*ax == rank || !detail::mul(shape[*ax], strides[*ax], out.strides[*ax]))
        out.strides[*ax] = elem_size;
    return out;
}

namespace detail {

constexpr Expected<Shape> merge_shapes(const Shape& a, const Shape& b) noexcept {
    Shape result;
    result.rank = a.rank > b.rank ? a.rank : b.rank;
    if (result.rank > MAX_RANK) return ErrorCode::RankExceeded;
    for (std::size_t k = 1; k <= result.rank; ++k) {
        const auto x = k <= a.rank ? a[a.rank - k] : 1;
        const auto y = k <= b.rank ? b[b.rank - k] : 1;
        if (x < 0 || y < 0) return ErrorCode::InvalidExtent;
        if (x != y && x != 1 && y != 1) return ErrorCode::IncompatibleBroadcast;
        // A zero extent broadcast with a one stays zero.
        result.dims[result.rank - k] = x == 1 ? y : x;
    }
    return result;
}

} // namespace detail

constexpr Expected<Shape> broadcast_shapes(std::initializer_list<Shape> shapes) noexcept {
    Shape result;
    for (const auto& s : shapes) {
        const auto merged = detail::merge_shapes(result, s);
        if (!merged) return merged.error();
        result = *merged;
    }
    const auto n = detail::count(result.rank, result.dims);
    if (!n) return n.error();
    return result;
}

constexpr Expected<Shape> broadcast_shapes(const Shape& a, const Shape& b) noexcept {
    const auto result = detail::merge_shapes(a, b);
    if (!result) return result.error();
    const auto n = detail::count(result->rank, result->dims);
    if (!n) return n.error();
    return result;
}

constexpr Expected<TensorLayout> TensorLayout::broadcast_to(const Shape& target) const noexcept {
    if (auto valid = span_bytes(); !valid) return valid.error();
    const auto n = detail::count(target.rank, target.dims);
    if (!n) return n.error();
    if (target.rank < rank) return ErrorCode::IncompatibleBroadcast;
    TensorLayout out{target.rank, target.dims, {}, byte_offset, elem_size};
    const auto pad = target.rank - rank;
    for (std::size_t i = 0; i < rank; ++i) {
        if (shape[i] == target[pad + i]) out.strides[pad + i] = strides[i];
        else if (shape[i] != 1) return ErrorCode::IncompatibleBroadcast;
    }
    return out;
}

constexpr Expected<TensorLayout> broadcast_to(const TensorLayout& input,
                                               const Shape& target) noexcept {
    return input.broadcast_to(target);
}

template<class... Rest>
constexpr auto broadcast_layouts(const TensorLayout& first, const Rest&... rest) noexcept
    -> Expected<std::array<TensorLayout, 1 + sizeof...(Rest)>> {
    static_assert((std::is_same_v<TensorLayout, Rest> && ...));
    const auto target = broadcast_shapes({first.extents(), rest.extents()...});
    if (!target) return target.error();
    std::array<TensorLayout, 1 + sizeof...(Rest)> result;
    std::size_t i = 0;
    for (const auto* layout : {&first, &rest...}) {
        const auto expanded = layout->broadcast_to(*target);
        if (!expanded) return expanded.error();
        result[i++] = *expanded;
    }
    return result;
}

namespace detail {

// All operands have the same valid shape. Pack runs in place, left to right.
// At each carry the outer stride must equal a full inner traversal. A failed
// test forces a loop boundary, even if more axes are added to the inner run.
template<std::size_t N>
constexpr void collapse(std::array<TensorLayout, N>& layouts) noexcept {
    const auto rank = layouts[0].rank;
    std::size_t used = 0;
    for (std::size_t i = 0; i < rank; ++i) {
        const auto size = layouts[0].shape[i];
        if (size == 1) continue;
        if (size == 0) {
            for (auto& t : layouts) {
                t.shape[0] = 0;
                t.strides[0] = t.elem_size;
            }
            used = 1;
            break;
        }
        bool merge = used != 0;
        if (merge) {
            for (const auto& t : layouts) {
                index_t carry;
                if (!mul(t.strides[i], size, carry) || carry != t.strides[used - 1]) {
                    merge = false;
                    break;
                }
            }
        }
        // A zero later in the shape can make numel zero even if this partial
        // product overflows. Leave such axes split until we reach the zero.
        index_t extent = size, combined;
        if (merge && mul(layouts[0].shape[used - 1], size, combined)) {
            --used;
            extent = combined;
        }
        for (auto& t : layouts) {
            t.shape[used] = extent;
            t.strides[used] = t.strides[i];
        }
        ++used;
    }
    for (auto& t : layouts) t.rank = used;
}

} // namespace detail

template<std::size_t N>
constexpr Expected<std::array<TensorLayout, N>>
coalesce_dims(std::array<TensorLayout, N> layouts) noexcept {
    static_assert(N >= 1 && N <= 4, "coalescing supports one to four operands");
    for (const auto& t : layouts) {
        if (auto valid = t.span_bytes(); !valid) return valid.error();
        if (t.rank != layouts[0].rank) return ErrorCode::ShapeMismatch;
        for (std::size_t i = 0; i < t.rank; ++i) {
            if (t.shape[i] != layouts[0].shape[i]) return ErrorCode::ShapeMismatch;
        }
    }
    detail::collapse(layouts);
    return layouts;
}

template<class... Rest>
constexpr auto coalesce_dims(const TensorLayout& first, const Rest&... rest) noexcept {
    return coalesce_dims(std::array{first, rest...});
}

constexpr Expected<TensorLayout> TensorLayout::reshape(Shape target) const noexcept {
    const auto span = span_bytes();
    if (!span) return span.error();
    if (target.rank > MAX_RANK) return ErrorCode::RankExceeded;
    const auto n = *numel();
    std::size_t inferred = target.rank;
    bool explicit_zero = false;
    for (std::size_t i = 0; i < target.rank; ++i) {
        explicit_zero |= target[i] == 0;
        if (target[i] != -1) continue;
        if (inferred != target.rank) return ErrorCode::InvalidExtent;
        inferred = i;
        // Infer zero before multiplying potentially enormous remaining axes.
        target.dims[i] = n == 0 ? 0 : 1;
    }
    const auto known = detail::count(target.rank, target.dims);
    if (!known) return known.error();
    if (inferred != target.rank) {
        if (explicit_zero) return ErrorCode::ShapeMismatch;
        if (n != 0) {
            if (n % *known != 0) return ErrorCode::ShapeMismatch;
            target.dims[inferred] = n / *known;
        }
    } else if (n != *known) {
        return ErrorCode::ShapeMismatch;
    }

    TensorLayout out{target.rank, target.dims, {}, byte_offset, elem_size};
    if (n == 0) return out;
    std::array runs{*this};
    detail::collapse(runs);
    const auto& src = runs[0];

    // Factor each maximal run from its innermost end. A non-singleton output
    // dimension may split a run but cannot straddle two distinct runs.
    std::size_t run = src.rank;
    index_t remaining = 1, stride = elem_size;
    for (std::size_t i = target.rank; i-- > 0;) {
        const auto size = target[i];
        if (size == 1) {
            if (i + 1 == target.rank ||
                !detail::mul(target[i + 1], out.strides[i + 1], out.strides[i]))
                out.strides[i] = elem_size;
            continue;
        }
        if (remaining == 1) {
            if (run == 0) return ErrorCode::NonContiguousReshape;
            --run;
            remaining = src.shape[run];
            stride = src.strides[run];
        }
        if (remaining % size != 0) return ErrorCode::NonContiguousReshape;
        out.strides[i] = stride;
        remaining /= size;
        if (remaining > 1 && !detail::mul(stride, size, stride)) return ErrorCode::Overflow;
    }
    return out;
}

} // namespace tsb
