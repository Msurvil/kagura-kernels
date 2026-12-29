#include "internal.hpp"
#include "simd_integer.hpp"

namespace parity::detail {
namespace {
__m256 load(const float* a) noexcept { return _mm256_loadu_ps(a); }
__m256 load(const Fp16* a) noexcept {
    return _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(a)));
}
__m256 load(const Bf16* a) noexcept {
    const auto half = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a));
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(half), 16));
}

template<class T>
float accumulate(std::span<const T> a, std::span<const T> b) noexcept {
    __m256 acc = _mm256_setzero_ps();
    const auto end = a.size() - a.size() % 8;
    for (std::size_t i = 0; i < end; i += 8)
        acc = _mm256_fmadd_ps(load(a.data() + i), load(b.data() + i), acc);
    float lanes[8];
    _mm256_storeu_ps(lanes, acc);
    return finish_dot(lanes, a, b, end);
}

template<bool centered>
std::int32_t integer_dot(const std::int8_t* w, const std::uint8_t* x) noexcept {
    const auto a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w));
    const auto b = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x));
    // Split each byte before the saturating pair sum. Even 2 * 128 * -128 fits.
    // For centered inputs subtract the complemented high bit, giving x - 128.
    const auto mask = _mm256_set1_epi8(-128);
    const auto lo = _mm256_andnot_si256(mask, b);
    const auto hi = centered ? _mm256_andnot_si256(b, mask) : _mm256_and_si256(mask, b);
    const auto ones = _mm256_set1_epi16(1);
    const auto low = _mm256_madd_epi16(_mm256_maddubs_epi16(lo, a), ones);
    const auto high = _mm256_madd_epi16(_mm256_maddubs_epi16(hi, a), ones);
    return horizontal_sum(centered ? _mm256_sub_epi32(low, high) : _mm256_add_epi32(low, high));
}
} // namespace

float simd_dot(std::span<const float> a, std::span<const float> b) noexcept {
    return accumulate(a, b);
}
float simd_dot(std::span<const Fp16> a, std::span<const Fp16> b) noexcept {
    return accumulate(a, b);
}
float simd_dot(std::span<const Bf16> a, std::span<const Bf16> b) noexcept {
    return accumulate(a, b);
}
std::int32_t avx2_raw(const std::int8_t* w, const std::uint8_t* x) noexcept {
    return integer_dot<false>(w, x);
}
float avx2_scaled(std::span<const WeightBlock> w, std::span<const ActivationBlock> x) noexcept {
    return scaled_dot<integer_dot<true>>(w, x);
}
} // namespace parity::detail
