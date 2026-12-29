// SPDX-License-Identifier: MIT
#include "baseline.hpp"

#include <immintrin.h>
#include <type_traits>

namespace bench {
namespace {
template<class Row>
struct Vector {
    static constexpr bool half = std::is_same_v<Row, F16>;

    static void pack(const float* x, Row& r) noexcept {
        if constexpr (half) {
            for (std::size_t i = 0; i < D; i += 8) {
                const auto v = _mm256_cvtps_ph(_mm256_loadu_ps(x + i), _MM_FROUND_TO_NEAREST_INT);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(r.data + i), v);
            }
        } else {
            std::copy_n(x, D, r.data);
        }
    }

    static __m256 load(const Row& r, std::size_t i) noexcept {
        if constexpr (half)
            return _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(r.data + i)));
        else
            return _mm256_loadu_ps(r.data + i);
    }

    static float dot(const float* q, const Row& k) noexcept {
        __m256 a = _mm256_setzero_ps(), b = a, c = a, d = a;
        for (std::size_t i = 0; i < D; i += 32) {
            a = _mm256_fmadd_ps(_mm256_loadu_ps(q + i), load(k, i), a);
            b = _mm256_fmadd_ps(_mm256_loadu_ps(q + i + 8), load(k, i + 8), b);
            c = _mm256_fmadd_ps(_mm256_loadu_ps(q + i + 16), load(k, i + 16), c);
            d = _mm256_fmadd_ps(_mm256_loadu_ps(q + i + 24), load(k, i + 24), d);
        }
        const auto sum = _mm256_add_ps(_mm256_add_ps(a, b), _mm256_add_ps(c, d));
        auto x = _mm_add_ps(_mm256_castps256_ps128(sum), _mm256_extractf128_ps(sum, 1));
        x = _mm_add_ps(x, _mm_movehl_ps(x, x));
        return _mm_cvtss_f32(_mm_add_ss(x, _mm_shuffle_ps(x, x, 1)));
    }

    static void accum(float* out, float w, const Row& v) noexcept {
        const auto weight = _mm256_set1_ps(w);
        for (std::size_t i = 0; i < D; i += 8)
            _mm256_storeu_ps(out + i, _mm256_fmadd_ps(load(v, i), weight, _mm256_loadu_ps(out + i)));
    }
};
} // namespace

constinit const Baseline<F32> avx_f32 = baseline<F32, Vector<F32>>();
constinit const Baseline<F16> avx_f16 = baseline<F16, Vector<F16>>();
} // namespace bench
