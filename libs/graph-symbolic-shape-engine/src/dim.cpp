#include <symshape/dim.hpp>

#include <bit>
#include <limits>

namespace symshape {
namespace {

using UInt = std::uint64_t;
constexpr Int highest = (std::numeric_limits<Int>::max)();
constexpr Int lowest = (std::numeric_limits<Int>::min)();

constexpr UInt magnitude(Int x) noexcept {
    const UInt bits = static_cast<UInt>(x);
    return x < 0 ? UInt{0} - bits : bits;
}

// Three products of 63-bit magnitudes (possibly 2^63) plus a bias fit
// in 128 unsigned bits. Keep the two signs separate until the final sum.
struct Wide {
    UInt high{}, low{};

    void add(UInt x) noexcept {
        low += x;
        high += low < x;
    }

    void add_product(UInt a, UInt b) noexcept {
        if (((a | b) >> 32) == 0) {
            add(a * b);
            return;
        }
        const UInt a0 = static_cast<std::uint32_t>(a), a1 = a >> 32;
        const UInt b0 = static_cast<std::uint32_t>(b), b1 = b >> 32;
        const UInt p = a0 * b1, q = a1 * b0;
        add(a0 * b0);
        add(p << 32);
        add(q << 32);
        high += a1 * b1 + (p >> 32) + (q >> 32);
    }
};

} // namespace

Dim operator+(Dim lhs, Dim rhs) noexcept {
    if (lhs.error_ != Error::none) return lhs;
    if (rhs.error_ != Error::none) return rhs;
    for (std::size_t i = 0; i < lhs.terms_.size(); ++i) {
        Int& a = lhs.terms_[i];
        const Int b = rhs.terms_[i];
        if ((b > 0 && a > highest - b) || (b < 0 && a < lowest - b))
            return Dim{Error::overflow};
        a += b;
    }
    return lhs;
}

Dim operator-(Dim lhs, Dim rhs) noexcept {
    if (lhs.error_ != Error::none) return lhs;
    if (rhs.error_ != Error::none) return rhs;
    for (std::size_t i = 0; i < lhs.terms_.size(); ++i) {
        Int& a = lhs.terms_[i];
        const Int b = rhs.terms_[i];
        if ((b > 0 && a < lowest + b) || (b < 0 && a > highest + b))
            return Dim{Error::overflow};
        a -= b;
    }
    return lhs;
}

Dim operator*(Dim lhs, Dim rhs) noexcept {
    if (lhs.error_ != Error::none) return lhs;
    if (rhs.error_ != Error::none) return rhs;
    if (!rhs.is_constant()) {
        if (!lhs.is_constant()) return Dim{Error::non_affine};
        return rhs * lhs;
    }
    const Int scale = rhs.offset();
    for (Int& term : lhs.terms_) {
        const bool negative = (term < 0) != (scale < 0);
        Wide product;
        product.add_product(magnitude(term), magnitude(scale));
        if (product.high || product.low > static_cast<UInt>(highest) + negative)
            return Dim{Error::overflow};
        term = std::bit_cast<Int>(negative ? UInt{0} - product.low : product.low);
    }
    return lhs;
}

Dim operator/(Dim expr, Int divisor) noexcept {
    if (expr.error_ != Error::none) return expr;
    if (divisor == 0) return Dim{Error::zero_divisor};
    for (Int& term : expr.terms_) {
        if (term == lowest && divisor == -1) return Dim{Error::overflow};
        if (term % divisor != 0) return Dim{Error::non_affine};
        term /= divisor;
    }
    return expr;
}

Result<Int> Dim::resolve(Bindings values) const noexcept {
    if (error_ != Error::none) return {0, error_};
    if (!values.valid()) return {0, Error::invalid_binding};
    Wide positive, negative;
    (offset() < 0 ? negative : positive).add(magnitude(offset()));
    const Int symbols[]{values.b, values.s, values.h};
    for (std::size_t i = 0; i < 3; ++i) {
        const Int term = terms_[i];
        if (term != 0)
            (term < 0 ? negative : positive).add_product(
                magnitude(term), static_cast<UInt>(symbols[i]));
    }
    const UInt borrow = positive.low < negative.low;
    if (positive.high < negative.high + borrow) return {0, Error::negative_extent};
    const UInt result = positive.low - negative.low;
    if (positive.high != negative.high + borrow || result > static_cast<UInt>(highest))
        return {0, Error::overflow};
    return {static_cast<Int>(result)};
}

} // namespace symshape
