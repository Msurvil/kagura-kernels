#include "kernels.hpp"

#include <immintrin.h>

namespace simd_cosine::detail {
namespace {

inline __m256d load4(const float* p) noexcept {
    return _mm256_cvtps_pd(_mm_loadu_ps(p));
}

inline double sum4(__m256d x) noexcept {
    const __m128d pairs = _mm_add_pd(_mm256_castpd256_pd128(x), _mm256_extractf128_pd(x, 1));
    return _mm_cvtsd_f64(_mm_add_sd(pairs, _mm_unpackhi_pd(pairs, pairs)));
}

inline __m256i load16(const std::int8_t* p) noexcept {
    return _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)));
}

inline int sum8(__m256i x) noexcept {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(x), _mm256_extracti128_si256(x, 1));
    s = _mm_add_epi32(s, _mm_srli_si128(s, 8));
    return _mm_cvtsi128_si32(_mm_add_epi32(s, _mm_srli_si128(s, 4)));
}

struct Avx2 {
    static void scale(float* row, std::size_t d, double factor) noexcept {
        const __m256d f = _mm256_set1_pd(factor);
        std::size_t i = 0;
        for (; i + 4 <= d; i += 4) {
            _mm_storeu_ps(row + i, _mm256_cvtpd_ps(_mm256_mul_pd(load4(row + i), f)));
        }
        for (; i < d; ++i) {
            row[i] = static_cast<float>(row[i] * factor);
        }
    }

    static float absmax(const float* row, std::size_t d) noexcept {
        __m256 peak = _mm256_setzero_ps();
        std::size_t i = 0;
        for (; i + 8 <= d; i += 8) {
            const __m256 x = _mm256_loadu_ps(row + i);
            peak = _mm256_max_ps(peak, _mm256_andnot_ps(_mm256_set1_ps(-0.0f), x));
        }
        __m128 m = _mm_max_ps(_mm256_castps256_ps128(peak), _mm256_extractf128_ps(peak, 1));
        m = _mm_max_ps(m, _mm_movehl_ps(m, m));
        float result = _mm_cvtss_f32(_mm_max_ss(m, _mm_shuffle_ps(m, m, 1)));
        for (; i < d; ++i) {
            result = std::max(result, std::abs(row[i]));
        }
        return result;
    }

    static void encode(const float* row, std::size_t d, float scale,
                       std::int8_t* dest) noexcept {
        const __m256 divisor = _mm256_set1_ps(scale);
        std::size_t i = 0;
        for (; i + 8 <= d; i += 8) {
            const __m256 x = _mm256_div_ps(_mm256_loadu_ps(row + i), divisor);
            const __m256i codes = _mm256_cvtps_epi32(x);
            const __m128i words = _mm_packs_epi32(_mm256_castsi256_si128(codes),
                                                   _mm256_extracti128_si256(codes, 1));
            const __m128i bytes = _mm_packs_epi16(words, words);
            // Saturation to -128 is possible if a subnormal scale rounded down.
            _mm_storel_epi64(reinterpret_cast<__m128i*>(dest + i),
                             _mm_max_epi8(bytes, _mm_set1_epi8(-127)));
        }
        for (; i < d; ++i) {
            dest[i] = quantize_one(row[i], scale);
        }
    }

    template <std::size_t Count>
    static void dot(const float* row, const float* queries, std::size_t d,
                    double* sums) noexcept {
        __m256d lo[Count]{}, hi[Count]{};
        std::size_t i = 0;
        for (; i + 8 <= d; i += 8) {
            const __m256d x = load4(row + i);
            const __m256d y = load4(row + i + 4);
            for (std::size_t j = 0; j < Count; ++j) {
                const float* query = queries + j * d + i;
                lo[j] = _mm256_fmadd_pd(x, load4(query), lo[j]);
                hi[j] = _mm256_fmadd_pd(y, load4(query + 4), hi[j]);
            }
        }
        for (std::size_t j = 0; j < Count; ++j) {
            sums[j] = sum4(_mm256_add_pd(lo[j], hi[j]));
            for (std::size_t t = i; t < d; ++t) {
                sums[j] += static_cast<double>(row[t]) * queries[j * d + t];
            }
        }
    }

    template <std::size_t Count>
    static void dot(const std::int8_t* row, const std::int8_t* queries, std::size_t d,
                    std::int64_t* sums) noexcept {
        std::fill_n(sums, Count, std::int64_t{0});
        std::size_t i = 0;
        while (d - i >= 16) {
            // The whole block, including the horizontal sum, fits in int32
            // even for -128 * -128. Widen block totals for longer vectors.
            const std::size_t end = i + std::min<std::size_t>(d - i, 65536);
            __m256i acc[Count]{};
            for (; i + 16 <= end; i += 16) {
                const __m256i x = load16(row + i);
                for (std::size_t j = 0; j < Count; ++j) {
                    const __m256i q = load16(queries + j * d + i);
                    acc[j] = _mm256_add_epi32(acc[j], _mm256_madd_epi16(x, q));
                }
            }
            for (std::size_t j = 0; j < Count; ++j) {
                sums[j] += sum8(acc[j]);
            }
        }
        for (; i < d; ++i) {
            for (std::size_t j = 0; j < Count; ++j) {
                sums[j] += row[i] * queries[j * d + i];
            }
        }
    }
};

} // namespace
constinit const Kernels avx2 = make_kernels<Avx2>();
} // namespace simd_cosine::detail
