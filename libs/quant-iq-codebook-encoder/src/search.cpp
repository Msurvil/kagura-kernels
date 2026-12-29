#include "search.hpp"

#if defined(IQ_HAS_AVX2) && defined(_MSC_VER)
#include <intrin.h>
#endif

namespace iq {

bool avx2_available() noexcept {
#if defined(IQ_HAS_AVX2) && defined(_MSC_VER)
    static const bool supported = [] {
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
    }();
    return supported;
#elif defined(IQ_HAS_AVX2)
    return __builtin_cpu_supports("avx2");
#else
    return false;
#endif
}

namespace detail {

template<format F>
static unsigned search_scalar(const double* costs) noexcept {
    double pairs[4][4];
    for (unsigned i = 0; i < 4; ++i) {
        const double a = costs[2 * i], b = costs[2 * i + 1];
        pairs[i][0] = 0;
        pairs[i][1] = a;
        pairs[i][2] = b;
        pairs[i][3] = a + b;
    }
    double best = 0;
    unsigned winner = 0;
    for (unsigned i = 0; i < masks<F>.size(); ++i) {
        const unsigned m = masks<F>[i];
        const double left = pairs[0][m & 3] + pairs[1][(m >> 2) & 3];
        const double right = pairs[2][(m >> 4) & 3] + pairs[3][m >> 6];
        const double score = left + right;
        if (i == 0 || score < best) {
            winner = i;
            best = score;
        }
    }
    return winner;
}

search_fn select(format kind, backend requested) noexcept {
    const bool ternary = kind == format::ternary;
#if defined(IQ_HAS_AVX2)
    if ((requested == backend::automatic || requested == backend::avx2) && avx2_available()) {
        return ternary ? search_avx2<format::ternary> : search_avx2<format::quaternary>;
    }
#endif
    if (requested == backend::automatic || requested == backend::scalar) {
        return ternary ? search_scalar<format::ternary> : search_scalar<format::quaternary>;
    }
    return nullptr;
}

} // namespace detail
} // namespace iq
