#include "pe_tile/gemv.hpp"

#if defined(PE_TILE_AVX2) && defined(_MSC_VER)
#include <intrin.h>
#endif

namespace pe_tile {

void gemv_scalar(const float* a, const float* x, float* y,
                 std::size_t rows, std::size_t cols) noexcept {
    for (std::size_t i = 0; i < rows; ++i) {
        float dot = 0.0f;
        for (std::size_t j = 0; j < cols; ++j) {
            dot += a[i * cols + j] * x[j];
        }
        y[i] = dot;
    }
}

#if defined(PE_TILE_AVX2)
void gemv_avx2(const float*, const float*, float*, std::size_t, std::size_t) noexcept;

static bool has_avx2_fma() noexcept {
#if defined(_MSC_VER)
    int regs[4]{};
    __cpuid(regs, 0);
    if (regs[0] < 7) {
        return false;
    }
    __cpuidex(regs, 1, 0);
    constexpr int needed = (1 << 12) | (1 << 27) | (1 << 28); // FMA, OSXSAVE, AVX
    if ((regs[2] & needed) != needed || (_xgetbv(0) & 6) != 6) {
        return false;
    }
    __cpuidex(regs, 7, 0);
    return (regs[1] & (1 << 5)) != 0;
#else
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#endif
}
#endif

GemvKernel select_gemv() noexcept {
#if defined(PE_TILE_AVX2)
    if (has_avx2_fma()) {
        return &gemv_avx2;
    }
#endif
    return &gemv_scalar;
}

} // namespace pe_tile
