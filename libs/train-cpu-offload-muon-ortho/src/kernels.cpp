#include "kernels.hpp"

#if defined(MUON_HAS_AVX2) && defined(_MSC_VER)
#include <intrin.h>
#endif

namespace muon {

bool avx2_available() noexcept {
#if !defined(MUON_HAS_AVX2)
    return false;
#elif defined(_MSC_VER)
    int reg[4]{};
    __cpuid(reg, 0);
    if (reg[0] < 7) {
        return false;
    }
    __cpuidex(reg, 1, 0);
    constexpr int required = (1 << 12) | (1 << 27) | (1 << 28); // FMA, OSXSAVE, AVX
    if ((reg[2] & required) != required || (_xgetbv(0) & 6) != 6) {
        return false;
    }
    __cpuidex(reg, 7, 0);
    return (reg[1] & (1 << 5)) != 0;
#else
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#endif
}

namespace detail {
namespace {

template<bool Gram>
void scalar_product(const Product& p) noexcept {
    for (std::size_t i = 0; i < p.rows; ++i) {
        const std::size_t end = Gram ? i + 1 : p.cols;
        for (std::size_t j = 0; j < end; ++j) {
            float sum = 0.0f;
            for (std::size_t k = 0; k < p.inner; ++k) {
                const float b = Gram ? p.right[j * p.inner + k] : p.right[k * p.cols + j];
                sum += p.left[i * p.inner + k] * b;
            }
            p.output[i * p.cols + j] = sum;
            if constexpr (Gram) {
                p.output[j * p.cols + i] = sum;
            }
        }
    }
}

} // namespace

void multiply(Backend backend, float* panel, const Product& p) noexcept {
#ifdef MUON_HAS_AVX2
    if (backend == Backend::avx2) {
        multiply_avx2(panel, p);
        return;
    }
#else
    (void)backend;
    (void)panel;
#endif
    if (p.gram) {
        scalar_product<true>(p);
    } else {
        scalar_product<false>(p);
    }
}

} // namespace detail
} // namespace muon
