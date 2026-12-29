#include "check.hpp"

#include <cmath>

namespace {

using fp_cvt::format;
using fp_cvt::storage_t;

// Interpret the value as an integer times a power of two, independently of
// the bit normalization and exponent rebasing in the conversion code.
template<format F, unsigned E, unsigned M>
void exhaust() {
    constexpr unsigned count = 1u << (E + M + 1);
    constexpr unsigned exp_mask = (1u << E) - 1;
    constexpr int bias = (1 << (E - 1)) - 1;
    constexpr unsigned unit = 1u << M;
    std::vector<storage_t<F>> raw(count);
    std::vector<float> expanded(count);
    for (unsigned i = 0; i < count; ++i) {
        raw[i] = static_cast<storage_t<F>>(i);
        const auto sign = i >= count / 2 ? 0x80000000u : 0u;
        const auto exponent = (i >> M) & exp_mask;
        const auto fraction = i % unit;
        const bool special = exponent == exp_mask &&
                             (F != format::e4m3 || fraction == unit - 1);
        const bool nan = special && fraction != 0;
        std::uint32_t expected;
        if (special) {
            expected = sign | 0x7f800000u | (fraction << (23 - M)) | (nan ? 0x400000u : 0u);
        } else {
            const auto significand = exponent == 0 ? fraction : unit + fraction;
            const int power = static_cast<int>(exponent ? exponent : 1) - bias - static_cast<int>(M);
            const auto value = static_cast<float>(std::ldexp(static_cast<double>(significand), power));
            expected = sign | test::bits(value);
        }
        expanded[i] = fp_cvt::convert_one<format::fp32, F>(raw[i]);
        CHECK(test::bits(expanded[i]) == expected);
        const auto back = fp_cvt::convert_one<F, format::fp32>(expanded[i]);
        CHECK(back == (nan ? i | (unit >> 1) : i));
    }
    test::all_targets<F>(raw.data(), count);
    test::parity<format::fp32, F>(expanded.data(), count);
    std::printf("Checked %u encodings of exp%u/mant%u\n", count, E, M);
}

} // namespace

int main() {
    std::puts(fp_cvt::avx2_available() ? "Forced AVX2 + F16C against scalar" : "Scalar fallback");
    ::exhaust<format::fp16, 5, 10>();
    ::exhaust<format::bf16, 8, 7>();
    ::exhaust<format::e4m3, 4, 3>();
    ::exhaust<format::e5m2, 5, 2>();
}
