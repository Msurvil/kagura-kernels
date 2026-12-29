#pragma once
#include "internal.hpp"
#include <immintrin.h>

namespace vnni_draft::detail {
namespace {

// Each ISA TU supplies its own four-byte dot. Internal linkage prevents the
// linker from folding differently targeted template instantiations together.
template<class Dot4>
float simd_dot(const Mxfp4* w, const Q8* x, std::size_t count, Dot4 dot4) noexcept {
    const __m128i mask = _mm_set1_epi8(15);
    const __m256i table = _mm256_broadcastsi128_si256(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(twice)));
    __m256 result = _mm256_setzero_ps();
    for (std::size_t i = 0; i < count; ++i) {
        const auto bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w[i].packed.data()));
        const auto lo = _mm_and_si128(bytes, mask);
        const auto hi = _mm_and_si128(_mm_srli_epi16(bytes, 4), mask);
        const auto indices = _mm256_set_m128i(_mm_unpackhi_epi8(lo, hi), _mm_unpacklo_epi8(lo, hi));
        const auto weights = _mm256_shuffle_epi8(table, indices);
        const auto q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x[i].values.data()));
        // Move the activation sign to the small weight, so |-128| fits in u8.
        const auto sums = dot4(_mm256_abs_epi8(q), _mm256_sign_epi8(weights, q));
        const auto half = _mm256_mul_ps(_mm256_cvtepi32_ps(sums), _mm256_set1_ps(0.5f));
        const auto scale = _mm256_set1_ps(scales[w[i].exponent] * x[i].scale);
        result = _mm256_fmadd_ps(half, scale, result);
    }
    auto r = _mm_add_ps(_mm256_castps256_ps128(result), _mm256_extractf128_ps(result, 1));
    r = _mm_add_ps(r, _mm_movehl_ps(r, r));
    return _mm_cvtss_f32(_mm_add_ss(r, _mm_shuffle_ps(r, r, 0x55)));
}

} // namespace
} // namespace vnni_draft::detail
