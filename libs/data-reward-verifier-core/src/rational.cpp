#include "rational.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <utility>

namespace reward_core::detail {
namespace {
using U = std::uint64_t;
using I = std::int64_t;
constexpr U max_positive = std::numeric_limits<I>::max();
constexpr U max_magnitude = max_positive + 1;
constexpr Evaluation overflow{MathError::overflow};

constexpr U magnitude(I n) noexcept {
    return n < 0 ? U{0} - static_cast<U>(n) : static_cast<U>(n);
}

// All callers reduce in unsigned arithmetic before restoring the sign.
Evaluation finish(U num, U den, bool negative) noexcept {
    if (num == 0) return exact({0});
    if (den > max_positive || num > (negative ? max_magnitude : max_positive)) return overflow;
    const I signed_num = num == max_magnitude ? std::numeric_limits<I>::min()
                       : negative ? -static_cast<I>(num) : static_cast<I>(num);
    return exact({signed_num, static_cast<I>(den)});
}

// A sum of two cross products fits in two words. Split each multiplication
// into 32-bit limbs so cancellation works identically on all target compilers.
struct Wide {
    U hi;
    U lo;
};

constexpr Wide product(U a, U b) noexcept {
    constexpr U mask = 0xffffffffULL;
    const U low = (a & mask) * (b & mask);
    const U left = (a >> 32) * (b & mask);
    const U right = (b >> 32) * (a & mask);
    const U mid = (left & mask) + (right & mask) + (low >> 32);
    return {(a >> 32) * (b >> 32) + (left >> 32) + (right >> 32) + (mid >> 32),
            (mid << 32) | (low & mask)};
}

// Divisors are at most INT64_MAX, so a doubled remainder fits in one word.
Wide quotient(Wide n, U divisor, U& remainder) noexcept {
    if (n.hi == 0) {
        remainder = n.lo % divisor;
        return {0, n.lo / divisor};
    }
    Wide q{n.hi / divisor, 0};
    remainder = n.hi % divisor;
    for (int i = 63; i >= 0; --i) {
        remainder = (remainder << 1) | ((n.lo >> i) & 1U);
        if (remainder >= divisor) {
            remainder -= divisor;
            q.lo |= U{1} << i;
        }
    }
    return q;
}

bool checked_product(U a, U b, U limit) noexcept {
    return a == 0 || b <= limit / a;
}
} // namespace

Evaluation exact(Rational r) noexcept {
    return {MathError::none, true, r,
            static_cast<double>(r.numerator) / static_cast<double>(r.denominator)};
}

Evaluation decimal(std::string_view mantissa, int exponent, bool negative) noexcept {
    // After trimming zeros a denominator of 10^scale retains at least
    // 2^scale or 5^scale. Thus a representable literal needs at most 62
    // fractional digits plus 19 integral digits.
    unsigned char digits[81];
    int length = 0;
    int trailing = 0;
    int scale = -exponent;
    bool fractional = false;
    for (char c : mantissa) {
        if (c == '.') {
            fractional = true;
            continue;
        }
        if (fractional) ++scale;
        if (length == 0 && c == '0') continue;
        if (length < 81) digits[length] = static_cast<unsigned char>(c - '0');
        ++length;
        trailing = c == '0' ? trailing + 1 : 0;
    }
    if (length == 0) return exact({0});
    length -= trailing;
    scale -= trailing;
    if (scale > 62 || length - scale > 19) return overflow;

    int twos = std::max(0, scale);
    int fives = twos;
    const auto cancel = [&](int factor, int& count) {
        while (count && digits[length - 1] % factor == 0) {
            int carry = 0;
            for (int i = 0; i < length; ++i) {
                const int n = carry * 10 + digits[i];
                digits[i] = static_cast<unsigned char>(n / factor);
                carry = n % factor;
            }
            --count;
        }
    };
    cancel(2, twos);
    cancel(5, fives);
    U den = U{1} << twos;
    for (int i = 0; i < fives; ++i) {
        if (den > max_positive / 5) return overflow;
        den *= 5;
    }
    U num = 0;
    for (int i = 0; i < length + std::max(0, -scale); ++i) {
        const U digit = i < length ? digits[i] : 0U;
        if (num > (max_magnitude - digit) / 10) return overflow;
        num = num * 10 + digit;
    }
    return finish(num, den, negative);
}

Evaluation negate(Rational r) noexcept {
    if (r.numerator == std::numeric_limits<I>::min()) return overflow;
    return exact({-r.numerator, r.denominator});
}

Evaluation add(Rational a, Rational b, bool subtract) noexcept {
    const U d1 = static_cast<U>(a.denominator);
    const U d2 = static_cast<U>(b.denominator);
    const U g = std::gcd(d1, d2);
    Wide x = product(magnitude(a.numerator), d2 / g);
    Wide y = product(magnitude(b.numerator), d1 / g);
    bool negative = a.numerator < 0;
    const bool opposite = negative != ((b.numerator < 0) != subtract);
    Wide sum{};
    if (opposite) {
        if (x.hi < y.hi || (x.hi == y.hi && x.lo < y.lo)) {
            std::swap(x, y);
            negative = !negative;
        }
        sum = {x.hi - y.hi - (x.lo < y.lo), x.lo - y.lo};
    } else {
        const U low = x.lo + y.lo;
        sum = {x.hi + y.hi + (low < x.lo), low};
    }
    if (sum.hi == 0 && sum.lo == 0) return exact({0});

    // The input fractions are reduced, so only the shared denominator
    // factor can cancel from the new numerator.
    U reduction = 1;
    if (g != 1) {
        U remainder = 0;
        quotient(sum, g, remainder);
        reduction = std::gcd(remainder, g);
        if (reduction != 1) sum = quotient(sum, reduction, remainder);
    }
    if (sum.hi || !checked_product(d1 / g, d2 / reduction, max_positive)) return overflow;
    return finish(sum.lo, (d1 / g) * (d2 / reduction), negative);
}

Evaluation multiply(Rational a, Rational b, bool divide) noexcept {
    U an = magnitude(a.numerator), bn = magnitude(b.numerator);
    U ad = static_cast<U>(a.denominator), bd = static_cast<U>(b.denominator);
    if (divide) {
        if (bn == 0) return {MathError::division_by_zero};
        std::swap(bn, bd);
    }
    if (!an || !bn) return exact({0});
    const U g = std::gcd(an, bd), h = std::gcd(bn, ad);
    an /= g;
    bd /= g;
    bn /= h;
    ad /= h;
    if (!checked_product(an, bn, max_magnitude) || !checked_product(ad, bd, max_positive))
        return overflow;
    return finish(an * bn, ad * bd, (a.numerator < 0) != (b.numerator < 0));
}

Evaluation power(Rational base, I exponent) noexcept {
    if (base.numerator == 0 && exponent == 0) return {MathError::domain};
    if (exponent < 0) {
        const auto inverse = multiply({1}, base, true);
        if (!inverse) return inverse;
        base = inverse.fraction;
    }
    auto result = exact({1});
    for (U n = magnitude(exponent); n; n >>= 1) {
        if (n & 1U) {
            result = multiply(result.fraction, base, false);
            if (!result) return result;
        }
        if (n > 1) {
            const auto square = multiply(base, base, false);
            if (!square) return square;
            base = square.fraction;
        }
    }
    return result;
}

Evaluation root(Rational r) noexcept {
    if (r.numerator < 0) return {MathError::domain};
    const auto num = static_cast<U>(std::sqrt(static_cast<double>(r.numerator)));
    const auto den = static_cast<U>(std::sqrt(static_cast<double>(r.denominator)));
    if (num * num == static_cast<U>(r.numerator) && den * den == static_cast<U>(r.denominator))
        return exact({static_cast<I>(num), static_cast<I>(den)});
    return {MathError::none, false, {}, std::sqrt(exact(r).value)};
}
} // namespace reward_core::detail
