// SPDX-License-Identifier: MIT
#include "kernels.hpp"

#include <immintrin.h>

namespace mla::detail {
namespace {

struct Avx2 {
    static float dot(const float* x, const float* y, size_t n) noexcept {
        // Four independent accumulation chains hide FMA latency on long rows.
        __m256 a = _mm256_setzero_ps();
        __m256 b = a, c = a, d = a;
        size_t i = 0;
        for (; i + 32 <= n; i += 32) {
            a = _mm256_fmadd_ps(_mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i), a);
            b = _mm256_fmadd_ps(_mm256_loadu_ps(x + i + 8), _mm256_loadu_ps(y + i + 8), b);
            c = _mm256_fmadd_ps(_mm256_loadu_ps(x + i + 16), _mm256_loadu_ps(y + i + 16), c);
            d = _mm256_fmadd_ps(_mm256_loadu_ps(x + i + 24), _mm256_loadu_ps(y + i + 24), d);
        }
        a = _mm256_add_ps(_mm256_add_ps(a, b), _mm256_add_ps(c, d));
        for (; i + 8 <= n; i += 8) {
            a = _mm256_fmadd_ps(_mm256_loadu_ps(x + i), _mm256_loadu_ps(y + i), a);
        }
        __m128 s = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
        s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        float result = _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps(s, s, 0x55)));
        for (; i < n; ++i) result += x[i] * y[i];
        return result;
    }

    template<bool rescale>
    static void update(float* dst, const float* src, float a, size_t n) noexcept {
        const __m256 factor = _mm256_set1_ps(a);
        size_t i = 0;
        for (; i + 8 <= n; i += 8) {
            const __m256 x = _mm256_loadu_ps(src + i);
            const __m256 y = _mm256_loadu_ps(dst + i);
            const __m256 result = rescale ? _mm256_fmadd_ps(factor, y, x)
                                          : _mm256_fmadd_ps(factor, x, y);
            _mm256_storeu_ps(dst + i, result);
        }
        Scalar::update<rescale>(dst + i, src + i, a, n - i);
    }

    template<CacheType type>
    static void widen(const std::byte* src, float* dst, size_t n) noexcept {
        size_t i = 0;
        for (; i + 8 <= n; i += 8) {
            __m128i bits;
            std::memcpy(&bits, src + 2 * i, sizeof(bits));
            if constexpr (type == CacheType::FP16) {
                _mm256_storeu_ps(dst + i, _mm256_cvtph_ps(bits));
            } else {
                const __m256i wide = _mm256_slli_epi32(_mm256_cvtepu16_epi32(bits), 16);
                _mm256_storeu_ps(dst + i, _mm256_castsi256_ps(wide));
            }
        }
        Scalar::widen<type>(src + 2 * i, dst + i, n - i);
    }
};

} // namespace

void run_avx2(const Shape& s, const Inputs& in, float* out, float* work,
              float scale, bool reference) noexcept {
    if (reference) explicit_mla<Avx2>(s, in, out, work, scale);
    else absorbed<Avx2>(s, in, out, work, scale);
}

} // namespace mla::detail
