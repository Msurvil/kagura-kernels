#include "imatrix/collector.hpp"

#include <cmath>

namespace imatrix::detail {
namespace {
constexpr int scale = 298;
constexpr std::uint64_t hidden = std::uint64_t{1} << 52;
}

// Every subtotal is an exactly representable sum of squares. A finite FP32
// value lies on a 2^-149 grid and has magnitude < 2^128. Even with 2^53
// rows, the integer here is < 2^(256 + 53 + 298) = 2^607.
void ExactSum::add(double subtotal) noexcept {
    if (subtotal == 0) return;
    const auto bits = std::bit_cast<std::uint64_t>(subtotal);
    auto significand = (bits & (hidden - 1)) | hidden;
    int shift = static_cast<int>(bits >> 52) - 1023 + scale - 52;
    if (shift < 0) {
        significand >>= -shift;
        shift = 0;
    }
    const auto index = static_cast<std::size_t>(shift / 64);
    const int offset = shift % 64;
    auto increment = [this](std::size_t i, std::uint64_t value) {
        while (value != 0) {
            words[i] += value;
            value = words[i] < value;
            ++i;
        }
    };
    increment(index, significand << offset);
    if (offset != 0) increment(index + 1, significand >> (64 - offset));
}

void ExactSum::merge(const ExactSum& other) noexcept {
    std::uint64_t carry = 0;
    for (std::size_t i = 0; i < words.size(); ++i) {
        const auto a = words[i];
        const auto sum = a + other.words[i];
        words[i] = sum + carry;
        carry = (sum < a || words[i] < sum);
    }
}

double ExactSum::rounded() const noexcept {
    std::size_t end = words.size();
    while (end && words[end - 1] == 0) --end;
    if (!end) return 0;
    const auto high = 64 * end - 1 - std::countl_zero(words[end - 1]);
    if (high <= 52) return std::ldexp(static_cast<double>(words[0]), -scale);

    // Keep 53 significant bits. At a halfway point the low retained bit
    // decides parity, unless there is another nonzero bit below the guard.
    const auto cut = high - 52;
    const auto index = cut / 64;
    const auto offset = cut % 64;
    auto retained = words[index] >> offset;
    if (offset && index + 1 < end) retained |= words[index + 1] << (64 - offset);
    const auto guard_word = (cut - 1) / 64;
    const auto guard = std::uint64_t{1} << ((cut - 1) % 64);
    if (words[guard_word] & guard) {
        auto sticky = words[guard_word] & (guard - 1);
        for (std::size_t i = 0; i < guard_word; ++i) sticky |= words[i];
        if (sticky || (retained & 1)) ++retained;
    }
    return std::ldexp(static_cast<double>(retained), static_cast<int>(cut) - scale);
}

} // namespace imatrix::detail
