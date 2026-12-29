#include "kernels.hpp"

#include <immintrin.h>

namespace ortho::detail {

double dot_avx2(Row x, Row y) {
    __m256d a = _mm256_setzero_pd(), b = a, c = a, d = a;
    std::size_t i = 0;
    for (; i + 16 <= x.size(); i += 16) {
        const double* p = x.data() + i;
        const double* q = y.data() + i;
        a = _mm256_fmadd_pd(_mm256_loadu_pd(p),      _mm256_loadu_pd(q),      a);
        b = _mm256_fmadd_pd(_mm256_loadu_pd(p + 4),  _mm256_loadu_pd(q + 4),  b);
        c = _mm256_fmadd_pd(_mm256_loadu_pd(p + 8),  _mm256_loadu_pd(q + 8),  c);
        d = _mm256_fmadd_pd(_mm256_loadu_pd(p + 12), _mm256_loadu_pd(q + 12), d);
    }
    a = _mm256_add_pd(_mm256_add_pd(a, b), _mm256_add_pd(c, d));
    for (; i + 4 <= x.size(); i += 4) {
        a = _mm256_fmadd_pd(_mm256_loadu_pd(x.data() + i), _mm256_loadu_pd(y.data() + i), a);
    }
    const __m128d pair = _mm_add_pd(_mm256_castpd256_pd128(a), _mm256_extractf128_pd(a, 1));
    double sum = _mm_cvtsd_f64(pair) + _mm_cvtsd_f64(_mm_unpackhi_pd(pair, pair));
    for (; i < x.size(); ++i) sum += x[i] * y[i];
    return sum;
}

void axpy_avx2(std::span<double> y, Row x, double scale) {
    const __m256d factor = _mm256_set1_pd(scale);
    std::size_t i = 0;
    for (; i + 4 <= x.size(); i += 4) {
        const __m256d src = _mm256_loadu_pd(x.data() + i);
        const __m256d dst = _mm256_loadu_pd(y.data() + i);
        _mm256_storeu_pd(y.data() + i, _mm256_fmadd_pd(factor, src, dst));
    }
    for (; i < x.size(); ++i) y[i] += scale * x[i];
}

} // namespace ortho::detail
