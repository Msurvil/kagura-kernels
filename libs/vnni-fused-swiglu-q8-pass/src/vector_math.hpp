#pragma once

#include <immintrin.h>

#include <limits>

namespace swiglu_q8::detail {

struct alignas(32) Constant {
    double lanes[4];
    constexpr Constant(double c) : lanes{c, c, c, c} {}
    __m256d load() const noexcept { return _mm256_load_pd(lanes); }
};

// Four lanes. The kernel only needs -40 <= x <= 208. This reduction works
// whenever the nearest power of two is a normal double and exp(x) is finite.
inline __m256d fast_exp(__m256d x) noexcept {
    static constexpr Constant coefficients[] = {
        1, 1, 0.5, 1.0 / 6, 1.0 / 24, 1.0 / 120, 1.0 / 720, 1.0 / 5040,
        1.0 / 40320, 1.0 / 362880, 1.0 / 3628800, 1.0 / 39916800, 1.0 / 479001600,
        0x1.8p52 + 1023.0, 1.4426950408889634074, 0.69314718055994530942, 2.3190468138462996e-17
    };
    const auto* c = coefficients;
#if defined(__clang__) && !defined(_MSC_VER)
    // Use vector memory operands instead of keeping 17 constants live.
    __asm__ volatile("" : "+r"(c));
#endif
    // Adding 1023 to 1.5 * 2^52 keeps the spacing at one and leaves
    // the biased exponent k + 1023 in the low bits of the rounded sum.
    const __m256d bias = c[13].load();
    const __m256d t = _mm256_fmadd_pd(x, c[14].load(), bias);
    const __m256d k = _mm256_sub_pd(t, bias);
    const __m256i power = _mm256_slli_epi64(_mm256_castpd_si256(t), 52);

    __m256d r = _mm256_fnmadd_pd(k, c[15].load(), x);
    r = _mm256_fnmadd_pd(k, c[16].load(), r);

    // On [-ln(2)/2, ln(2)/2] the degree-12 remainder is below 2.4e-16.
    const auto r2 = _mm256_mul_pd(r, r);
    auto even = c[12].load();
    auto odd  = c[11].load();
    even = _mm256_fmadd_pd(even, r2, c[10].load());
    odd  = _mm256_fmadd_pd(odd,  r2, c[9].load());
    even = _mm256_fmadd_pd(even, r2, c[8].load());
    odd  = _mm256_fmadd_pd(odd,  r2, c[7].load());
    even = _mm256_fmadd_pd(even, r2, c[6].load());
    odd  = _mm256_fmadd_pd(odd,  r2, c[5].load());
    even = _mm256_fmadd_pd(even, r2, c[4].load());
    odd  = _mm256_fmadd_pd(odd,  r2, c[3].load());
    even = _mm256_fmadd_pd(even, r2, c[2].load());
    odd  = _mm256_fmadd_pd(odd,  r2, c[1].load());
    even = _mm256_fmadd_pd(even, r2, c[0].load());
    return _mm256_mul_pd(_mm256_fmadd_pd(r, odd, even), _mm256_castsi256_pd(power));
}

inline __m256d silu(__m256d x) noexcept {
    // Below -208 even multiplication by FLT_MAX rounds to zero in FP32.
    // Above 40 the exponential cannot change the double denominator.
    x = _mm256_max_pd(x, _mm256_set1_pd(-208.0));
    const auto z = _mm256_sub_pd(_mm256_setzero_pd(), _mm256_min_pd(x, _mm256_set1_pd(40.0)));
    return _mm256_div_pd(x, _mm256_add_pd(_mm256_set1_pd(1.0), fast_exp(z)));
}

inline __m256d finite_or_zero(const float* p) noexcept {
    const auto v = _mm256_cvtps_pd(_mm_loadu_ps(p));
    const auto mag = _mm256_andnot_pd(_mm256_set1_pd(-0.0), v);
    const auto finite = _mm256_cmp_pd(mag, _mm256_set1_pd(std::numeric_limits<float>::max()), _CMP_LE_OQ);
    return _mm256_and_pd(v, finite);
}

inline __m128 product4(const float* gate, const float* up) noexcept {
    const auto x = finite_or_zero(gate);
    const auto y = finite_or_zero(up);
    const auto value = _mm256_mul_pd(silu(x), y);
    constexpr double limit = std::numeric_limits<float>::max();
    return _mm256_cvtpd_ps(_mm256_min_pd(_mm256_max_pd(value, _mm256_set1_pd(-limit)),
                                         _mm256_set1_pd(limit)));
}

// Input is finite. An odd retained bit pushes an exact tie up to even.
inline __m256 round_bf16(__m256 x) noexcept {
    const auto bits = _mm256_castps_si256(x);
    const auto odd = _mm256_and_si256(_mm256_srli_epi32(bits, 16), _mm256_set1_epi32(1));
    const auto bias = _mm256_add_epi32(odd, _mm256_set1_epi32(0x7fff));
    const auto rounded = _mm256_and_si256(_mm256_add_epi32(bits, bias), _mm256_set1_epi32(-65536));
    return _mm256_castsi256_ps(rounded);
}

template<bool Bf16>
inline __m256 apply_precision(__m256 value) noexcept {
    if constexpr (Bf16) {
        // Saturate a possible RNE overflow before absmax and division.
        constexpr float limit = 0x1.fep127f;
        return _mm256_min_ps(_mm256_max_ps(round_bf16(value), _mm256_set1_ps(-limit)),
                             _mm256_set1_ps(limit));
    }
    return value;
}

inline __m256 activate8(const float* gate, const float* up) noexcept {
    const auto lo = product4(gate, up);
#if defined(__clang__) && !defined(_MSC_VER)
    __asm__ volatile("" : : "x"(lo) : "memory");
#endif
    const auto hi = product4(gate + 4, up + 4);
    return _mm256_insertf128_ps(_mm256_castps128_ps256(lo), hi, 1);
}

} // namespace swiglu_q8::detail
