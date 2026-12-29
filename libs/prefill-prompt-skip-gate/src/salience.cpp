#include "kernels.hpp"

#include <cmath>
#include <initializer_list>
#include <stdexcept>

#if defined(PROMPT_SKIP_HAS_AVX2) && defined(_MSC_VER)
#include <intrin.h>
#endif

namespace prompt_skip {

bool avx2_available() noexcept {
#if !defined(PROMPT_SKIP_HAS_AVX2)
    return false;
#elif defined(_MSC_VER)
    int regs[4]{};
    __cpuid(regs, 0);
    if (regs[0] < 7) {
        return false;
    }
    __cpuidex(regs, 1, 0);
    constexpr int avx_osxsave = (1 << 28) | (1 << 27);
    if ((regs[2] & avx_osxsave) != avx_osxsave || (_xgetbv(0) & 6) != 6) {
        return false;
    }
    __cpuidex(regs, 7, 0);
    return (regs[1] & (1 << 5)) != 0;
#else
    return __builtin_cpu_supports("avx2") != 0;
#endif
}

namespace detail {
namespace {

void check_matrix(std::size_t elements, std::size_t rows, std::size_t columns) {
    if (columns == 0 || elements % columns != 0 || elements / columns != rows) {
        throw std::invalid_argument("feature matrix has wrong dimensions");
    }
}

// Keep four independent sums and the same reduction tree as the SIMD kernel.
double squared_norm(const float* values, std::size_t width) noexcept {
    double sums[4]{};
    std::size_t i = 0;
    for (; i + 4 <= width; i += 4) {
        for (std::size_t lane = 0; lane < 4; ++lane) {
            const double x = values[i + lane];
            sums[lane] += x * x;
        }
    }
    double total = (sums[0] + sums[1]) + (sums[2] + sums[3]);
    for (; i < width; ++i) {
        const double x = values[i];
        total += x * x;
    }
    return total;
}

} // namespace

void validate_weights(Weights weights) {
    for (float w : {weights.token_norm, weights.entropy, weights.delta_norm}) {
        if (!std::isfinite(w) || w < 0.0f) {
            throw std::invalid_argument("weights must be finite and nonnegative");
        }
    }
}

Backend resolve_backend(Backend backend) {
    switch (backend) {
    case Backend::automatic:
        return avx2_available() ? Backend::avx2 : Backend::scalar;
    case Backend::scalar:
        return backend;
    case Backend::avx2:
        if (avx2_available()) {
            return backend;
        }
        throw std::invalid_argument("AVX2 unavailable");
    }
    throw std::invalid_argument("unknown backend");
}

double entropy(const Features& features, std::size_t row) {
    const auto probabilities = features.probabilities.subspan(row * features.experts,
                                                             features.experts);
    double sum = 0.0;
    double h = 0.0;
    for (const double p : probabilities) {
        if (!(p >= 0.0 && p <= 1.0)) {
            throw std::invalid_argument("invalid routing probability");
        }
        sum += p;
        if (p > 0.0) {
            h -= p * std::log(p);
        }
    }
    if (std::abs(sum - 1.0) > 1e-5) {
        throw std::invalid_argument("routing probabilities must sum to one");
    }
    return h;
}

void scalar_scores(const Features& f, Weights w, std::size_t first,
                   std::span<double> scores) {
    for (std::size_t i = 0; i < scores.size(); ++i) {
        const auto row = first + i;
        const double x = w.token_norm == 0 ? 0.0 :
            squared_norm(f.tokens.data() + row * f.width, f.width);
        const double h = w.entropy == 0 ? 0.0 : entropy(f, row);
        const double d = w.delta_norm == 0 ? 0.0 :
            squared_norm(f.deltas.data() + row * f.width, f.width);
        scores[i] = w.token_norm * std::sqrt(x) + w.entropy * h + w.delta_norm * std::sqrt(d);
    }
}

void score_range(const Features& f, Weights w, std::size_t length, std::size_t first,
                 std::span<double> scores, Backend backend) {
    if (scores.empty()) {
        return;
    }
    if (w.token_norm != 0) {
        check_matrix(f.tokens.size(), length, f.width);
    }
    if (w.entropy != 0) {
        check_matrix(f.probabilities.size(), length, f.experts);
    }
    if (w.delta_norm != 0) {
        check_matrix(f.deltas.size(), length, f.width);
    }
    if (backend == Backend::scalar) {
        scalar_scores(f, w, first, scores);
    }
#ifdef PROMPT_SKIP_HAS_AVX2
    else {
        avx2_scores(f, w, first, scores);
    }
#endif
    // Finite float inputs cannot overflow these double accumulators.
    for (double score : scores) {
        if (!std::isfinite(score)) {
            throw std::invalid_argument("nonfinite token or delta");
        }
    }
}

} // namespace detail

void score_tokens(const Features& features, Weights weights, std::span<double> scores,
                  Backend backend) {
    detail::validate_weights(weights);
    detail::score_range(features, weights, scores.size(), 0, scores, detail::resolve_backend(backend));
}

} // namespace prompt_skip
