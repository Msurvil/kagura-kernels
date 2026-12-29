// SPDX-License-Identifier: MIT
#include "kernel.hpp"

#include <immintrin.h>

namespace fdc::detail {
namespace {

// Widen eight cache entries once, then reuse them for each query in the group.
template<KVType Type>
__m256 load8(const Element<Type>* x) noexcept {
    if constexpr (Type == KVType::FP32) {
        return _mm256_loadu_ps(x);
    } else {
        const auto bits = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x));
        if constexpr (Type == KVType::FP16) {
            return _mm256_cvtph_ps(bits);
        } else {
            return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(bits), 16));
        }
    }
}

double horizontal_sum(__m256d x) noexcept {
    const auto pair = _mm_add_pd(_mm256_castpd256_pd128(x), _mm256_extractf128_pd(x, 1));
    return _mm_cvtsd_f64(_mm_add_sd(pair, _mm_unpackhi_pd(pair, pair)));
}

struct Avx2Ops {
    template<class T>
    static void prefetch(const T* row, std::size_t dim) noexcept {
        for (std::size_t i = 0; i < dim; i += 64 / sizeof(T))
            _mm_prefetch(reinterpret_cast<const char*>(row + i), _MM_HINT_T0);
    }

    template<KVType Type, std::size_t Heads>
    static void dot(const float* query, const Element<Type>* key, std::size_t dim,
                    double* scores) noexcept {
        __m256d lo[Heads]{}, hi[Heads]{};
        for (std::size_t i = 0; i < dim; i += 8) {
            const auto x = load8<Type>(key + i);
            const auto k0 = _mm256_cvtps_pd(_mm256_castps256_ps128(x));
            const auto k1 = _mm256_cvtps_pd(_mm256_extractf128_ps(x, 1));
            for (std::size_t h = 0; h < Heads; ++h) {
                const auto* q = query + h * dim + i;
                lo[h] = _mm256_fmadd_pd(k0, _mm256_cvtps_pd(_mm_loadu_ps(q)), lo[h]);
                hi[h] = _mm256_fmadd_pd(k1, _mm256_cvtps_pd(_mm_loadu_ps(q + 4)), hi[h]);
            }
        }
        for (std::size_t h = 0; h < Heads; ++h)
            scores[h] = horizontal_sum(_mm256_add_pd(lo[h], hi[h]));
    }

    template<KVType Type, std::size_t Heads>
    static void add(const Element<Type>* value, std::size_t dim, const double* weights,
                    double (&acc)[Heads][max_dim]) noexcept {
        __m256d w[Heads];
        for (std::size_t h = 0; h < Heads; ++h) w[h] = _mm256_set1_pd(weights[h]);
        for (std::size_t i = 0; i < dim; i += 8) {
            const auto x = load8<Type>(value + i);
            const auto v0 = _mm256_cvtps_pd(_mm256_castps256_ps128(x));
            const auto v1 = _mm256_cvtps_pd(_mm256_extractf128_ps(x, 1));
            for (std::size_t h = 0; h < Heads; ++h) {
                auto* a = acc[h] + i;
                _mm256_storeu_pd(a, _mm256_fmadd_pd(w[h], v0, _mm256_loadu_pd(a)));
                _mm256_storeu_pd(a + 4, _mm256_fmadd_pd(w[h], v1, _mm256_loadu_pd(a + 4)));
            }
        }
    }
};

}  // namespace

void avx2(const Params& p, std::size_t begin, std::size_t end, Split out) noexcept {
    dispatch_type<Avx2Ops>(p, begin, end, out);
}

}  // namespace fdc::detail
