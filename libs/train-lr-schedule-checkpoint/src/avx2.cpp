#include "kernels.hpp"

#include <immintrin.h>

namespace trs::detail {
namespace {

inline __m256d accumulate_four(const float* values, __m256d acc) noexcept {
    const auto x = _mm256_cvtps_pd(_mm_loadu_ps(values));
    return _mm256_fmadd_pd(x, x, acc);
}

} // namespace

double sum_squared_avx2(std::span<const float> g) noexcept {
    __m256d a = _mm256_setzero_pd(), b = a, c = a, d = a;
    std::size_t i = 0;
    for (; g.size() - i >= 16; i += 16) {
        a = accumulate_four(g.data() + i, a);
        b = accumulate_four(g.data() + i + 4, b);
        c = accumulate_four(g.data() + i + 8, c);
        d = accumulate_four(g.data() + i + 12, d);
    }
    alignas(32) double lanes[16];
    _mm256_store_pd(lanes, a);
    _mm256_store_pd(lanes + 4, b);
    _mm256_store_pd(lanes + 8, c);
    _mm256_store_pd(lanes + 12, d);
    return finish_norm(lanes, g.subspan(i));
}

void scale_avx2(std::span<float> g, double coefficient) noexcept {
    const auto factor = _mm256_set1_pd(coefficient);
    std::size_t i = 0;
    for (; g.size() - i >= 4; i += 4) {
        const auto x = _mm256_cvtps_pd(_mm_loadu_ps(g.data() + i));
        _mm_storeu_ps(g.data() + i, _mm256_cvtpd_ps(_mm256_mul_pd(x, factor)));
    }
    for (; i < g.size(); ++i) {
        g[i] = static_cast<float>(g[i] * coefficient);
    }
}

} // namespace trs::detail
