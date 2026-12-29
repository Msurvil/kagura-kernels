#include "kernels.hpp"

#include <immintrin.h>

namespace prefill::detail {
namespace {

// All supported dimensions are multiples of eight. Input and output views
// can start at any element, including an offset into a packed page.
inline __m256d read4(const float* src) noexcept {
    return _mm256_cvtps_pd(_mm_loadu_ps(src));
}

inline __m256d read4(const double* src) noexcept {
    return _mm256_loadu_pd(src);
}

void load(double* dst, const float* src, std::size_t count) noexcept {
    for (std::size_t i = 0; i < count; i += 4) {
        _mm256_storeu_pd(dst + i, read4(src + i));
    }
}

template<class In>
void blend(double* dst, const In* src, std::size_t count, double a, double b) noexcept {
    const __m256d wa = _mm256_set1_pd(a);
    const __m256d wb = _mm256_set1_pd(b);
    for (std::size_t i = 0; i < count; i += 8) {
        const __m256d lo = _mm256_mul_pd(read4(dst + i), wa);
        const __m256d hi = _mm256_mul_pd(read4(dst + i + 4), wa);
        _mm256_storeu_pd(dst + i, _mm256_fmadd_pd(read4(src + i), wb, lo));
        _mm256_storeu_pd(dst + i + 4, _mm256_fmadd_pd(read4(src + i + 4), wb, hi));
    }
}

inline __m256 narrow8(const double* src) noexcept {
    const __m128 lo = _mm256_cvtpd_ps(read4(src));
    const __m128 hi = _mm256_cvtpd_ps(read4(src + 4));
    return _mm256_insertf128_ps(_mm256_castps128_ps256(lo), hi, 1);
}

void store(float* dst, const double* src, std::size_t count) noexcept {
    for (std::size_t i = 0; i < count; i += 8) {
        _mm256_storeu_ps(dst + i, narrow8(src + i));
    }
}

void store_bf16(BFloat16* dst, const double* src, std::size_t count) noexcept {
    for (std::size_t i = 0; i < count; i += 8) {
        const __m256i bits = _mm256_castps_si256(narrow8(src + i));
        const __m256i high = _mm256_srli_epi32(bits, 16);
        const __m256i odd = _mm256_and_si256(high, _mm256_set1_epi32(1));
        const __m256i bias = _mm256_add_epi32(odd, _mm256_set1_epi32(0x7fff));
        const __m256i rounded = _mm256_srli_epi32(_mm256_add_epi32(bits, bias), 16);
        const __m256i magnitude = _mm256_and_si256(bits, _mm256_set1_epi32(0x7fffffff));
        const __m256i nan = _mm256_cmpgt_epi32(magnitude, _mm256_set1_epi32(0x7f800000));
        const __m256i quiet = _mm256_or_si256(high, _mm256_set1_epi32(0x40));
        const __m256i words = _mm256_blendv_epi8(rounded, quiet, nan);
        const __m128i packed = _mm_packus_epi32(_mm256_castsi256_si128(words),
                                                _mm256_extracti128_si256(words, 1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), packed);
    }
}

} // namespace

const Kernels avx2{load, blend<float>, blend<double>, store, store_bf16};

} // namespace prefill::detail
