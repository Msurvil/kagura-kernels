#include "internal.hpp"

namespace parity {
namespace {
// Every finite float product is exact in double. Its 53-bit significand
// starts at exponent -350 or higher. Even 2^64 products of size < 2^256
// fit in 670 bits when measured in units of 2^-350.
using Word = std::uint64_t;
using Magnitude = std::array<Word, 11>;

void add_word(Magnitude& a, std::size_t i, Word part) noexcept {
    while (part != 0) {
        a[i] += part;
        part = a[i] < part;
        ++i;
    }
}

void add_product(Magnitude& a, double value) noexcept {
    const Word bits = std::bit_cast<Word>(value);
    const Word sig = (Word{1} << 52) | (bits & ((Word{1} << 52) - 1));
    const unsigned biased_exp = static_cast<unsigned>((bits >> 52) & 2047);
    const unsigned shift = biased_exp - (1023 - 298);
    const unsigned offset = shift % 64;
    add_word(a, shift / 64, sig << offset);
    if (offset) add_word(a, shift / 64 + 1, sig >> (64 - offset));
}

void subtract(Magnitude& a, const Magnitude& b) noexcept {
    Word borrow = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const auto next = a[i] < b[i] || (borrow && a[i] == b[i]);
        a[i] -= b[i] + borrow;
        borrow = next;
    }
}

double rounded(const Magnitude& a) noexcept {
    std::size_t end = a.size();
    while (end && a[end - 1] == 0) --end;
    if (!end) return 0;
    const int top = static_cast<int>(end * 64) - 1 - std::countl_zero(a[end - 1]);
    if (top <= 52) return std::ldexp(static_cast<double>(a[0]), -350);

    // Keep 53 bits and a guard bit. Bits below the guard distinguish a
    // halfway tie from a value that must round up.
    const int drop = top - 53;
    const auto i = static_cast<std::size_t>(drop / 64);
    const int offset = drop % 64;
    Word window = a[i] >> offset;
    if (offset && i + 1 < end) window |= a[i + 1] << (64 - offset);
    Word sig = window >> 1;
    if (window & 1) {
        Word sticky = a[i] & ((Word{1} << offset) - 1);
        for (std::size_t j = 0; j < i; ++j) sticky |= a[j];
        if (sticky || (sig & 1)) ++sig;
    }
    return std::ldexp(static_cast<double>(sig), drop + 1 - 350);
}
} // namespace

double gold_dot(std::span<const float> w, std::span<const float> x) {
    if (w.size() != x.size()) throw std::invalid_argument("gold length mismatch");
    Magnitude pos{}, neg{};
    double special = 0;
    for (std::size_t i = 0; i < w.size(); ++i) {
        const double product = static_cast<double>(w[i]) * x[i];
        if (!std::isfinite(product)) special += product;
        else if (product != 0) add_product(product < 0 ? neg : pos, product);
    }
    if (special != 0) return special;
    for (std::size_t i = pos.size(); i-- > 0;) {
        if (pos[i] == neg[i]) continue;
        if (pos[i] > neg[i]) {
            subtract(pos, neg);
            return rounded(pos);
        }
        subtract(neg, pos);
        return -rounded(neg);
    }
    return 0;
}

void gold_gemv(std::span<const float> w, std::span<const float> x, std::span<double> out) {
    detail::validate_matrix(w.size(), x.size(), out.size());
    for (std::size_t i = 0; i < out.size(); ++i)
        out[i] = gold_dot(w.subspan(i * x.size(), x.size()), x);
}
} // namespace parity
