#include "detail.hpp"

#if defined(RETENTION_HAS_AVX2) && defined(_MSC_VER)
#include <intrin.h>
#endif

namespace retention_guard {

bool avx2_fma_available() noexcept {
#if defined(RETENTION_HAS_AVX2) && defined(_MSC_VER)
    static const bool available = [] {
        int info[4]{};
        __cpuid(info, 0);
        if (info[0] < 7) return false;
        __cpuidex(info, 1, 0);
        constexpr int required = (1 << 12) | (1 << 27) | (1 << 28);
        if ((info[2] & required) != required || (_xgetbv(0) & 6) != 6) return false;
        __cpuidex(info, 7, 0);
        return (info[1] & (1 << 5)) != 0;
    }();
    return available;
#elif defined(RETENTION_HAS_AVX2)
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#else
    return false;
#endif
}

namespace detail {

Kernel select_kernel(Backend backend) {
    if (backend == Backend::scalar) return scalar_kernel;
#if defined(RETENTION_HAS_AVX2)
    if ((backend == Backend::automatic || backend == Backend::avx2_fma) && avx2_fma_available())
        return avx_kernel;
#endif
    if (backend == Backend::automatic) return scalar_kernel;
    throw std::invalid_argument("unsupported scoring backend");
}

namespace {

double partition(const Row& row) {
    Sum sum;
    for (std::size_t i = 0; i < row.size; ++i) sum.add(std::exp(row.centered(i)));
    return sum.value;
}

// Sum p log(p/q) + q - p. The linear correction integrates to zero,
// leaving nonnegative terms which retain precision close to identity.
double kl_term(double p, double q, double gap) {
    if (std::abs(gap) < 1e-4)
        return p * gap * gap * (0.5 - gap * (1.0 / 6 - gap * (1.0 / 24 - gap / 120)));
    if (std::abs(gap) < 0.01)
        return p * (gap + std::expm1(-gap));
    return p * gap + (q - p);
}

double js_term(double p, double q, double gap) {
    if (p + q == 0) return 0;
    const double r = std::abs(gap);
    if (r < 0.01) {
        // Series of (x tanh x - log cosh x)/2, x = |log(p/q)|/2.
        const double t = r * r;
        return (p + q) * t * (1.0 / 16 - t * (1.0 / 128 - t / 1152));
    }
    const double log_share = std::log1p(std::abs(p - q) / (p + q));
    return 0.5 * ((p + q) * log_share - std::min(p, q) * r);
}

template<bool Search>
Divergence reduce(const Row& row, double inverse, double offset, double target_direction) {
    Sum kl, jsd, slope;
    for (std::size_t i = 0; i < row.size; ++i) {
        const double p = row.probabilities[i];
        const double q = std::exp(row.centered(i)) * inverse;
        const double gap = offset - row.alpha * (row.direction[i] - row.peak_direction);
        kl.add(kl_term(p, q, gap));
        if constexpr (Search)
            slope.add(q * (target_direction - row.direction[i]));
        else
            jsd.add(js_term(p, q, gap));
    }
    return {kl.value, jsd.value, slope.value};
}

}  // namespace

const Kernel scalar_kernel{partition, reduce<false>};
const Kernel search_kernel{partition, reduce<true>};

}  // namespace detail
}  // namespace retention_guard
