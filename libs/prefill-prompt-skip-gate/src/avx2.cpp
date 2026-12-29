#include "kernels.hpp"

#include <immintrin.h>

namespace prompt_skip::detail {
namespace {

double squared_norm(const float* values, std::size_t width) noexcept {
    __m256d sums = _mm256_setzero_pd();
    std::size_t i = 0;
    for (; i + 4 <= width; i += 4) {
        const __m256d x = _mm256_cvtps_pd(_mm_loadu_ps(values + i));
        sums = _mm256_add_pd(sums, _mm256_mul_pd(x, x));
    }
    const __m256d swapped = _mm256_permute4x64_pd(sums, _MM_SHUFFLE(2, 3, 0, 1));
    const __m256d pairs = _mm256_add_pd(sums, swapped);
    double total = _mm_cvtsd_f64(_mm_add_sd(_mm256_castpd256_pd128(pairs),
                                            _mm256_extractf128_pd(pairs, 1)));
    for (; i < width; ++i) {
        const double x = values[i];
        total += x * x;
    }
    return total;
}

} // namespace

void avx2_scores(const Features& f, Weights w, std::size_t first, std::span<double> scores) {
    const __m256d wx = _mm256_set1_pd(w.token_norm);
    const __m256d wh = _mm256_set1_pd(w.entropy);
    const __m256d wd = _mm256_set1_pd(w.delta_norm);
    std::size_t i = 0;
    for (; i + 4 <= scores.size(); i += 4) {
        double x[4]{}, h[4]{}, d[4]{};
        for (std::size_t lane = 0; lane < 4; ++lane) {
            const auto row = first + i + lane;
            if (w.token_norm != 0) {
                x[lane] = squared_norm(f.tokens.data() + row * f.width, f.width);
            }
            if (w.entropy != 0) {
                h[lane] = entropy(f, row);
            }
            if (w.delta_norm != 0) {
                d[lane] = squared_norm(f.deltas.data() + row * f.width, f.width);
            }
        }
        const auto token = _mm256_mul_pd(wx, _mm256_sqrt_pd(_mm256_loadu_pd(x)));
        const auto gate = _mm256_mul_pd(wh, _mm256_loadu_pd(h));
        const auto delta = _mm256_mul_pd(wd, _mm256_sqrt_pd(_mm256_loadu_pd(d)));
        _mm256_storeu_pd(scores.data() + i, _mm256_add_pd(_mm256_add_pd(token, gate), delta));
    }
    scalar_scores(f, w, first + i, scores.subspan(i));
}

} // namespace prompt_skip::detail
