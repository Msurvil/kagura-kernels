#include "detail.hpp"

#include <cmath>
#if defined(QLFR_AVX2) && defined(_MSC_VER)
#include <intrin.h>
#endif

namespace qlfr {

bool avx2_fma_available() noexcept {
#if defined(QLFR_AVX2) && defined(_MSC_VER)
    int registers[4]{};
    __cpuid(registers, 0);
    if (registers[0] < 7) {
        return false;
    }
    __cpuidex(registers, 1, 0);
    constexpr int required = (1 << 27) | (1 << 28) | (1 << 12);
    if ((registers[2] & required) != required || (_xgetbv(0) & 6) != 6) {
        return false;
    }
    __cpuidex(registers, 7, 0);
    return (registers[1] & (1 << 5)) != 0;
#elif defined(QLFR_AVX2)
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#else
    return false;
#endif
}

void detail::add_scalar(float* block, const float* b, const float* a, std::size_t rank,
                        std::size_t stride, std::size_t count, float scale) noexcept {
    for (std::size_t j = 0; j < count; ++j) {
        float dot = 0;
        for (std::size_t k = 0; k < rank; ++k) {
            dot = std::fma(b[k], a[k * stride + j], dot);
        }
        block[j] = std::fma(scale, dot, block[j]);
    }
}

} // namespace qlfr
