#include "kernel.hpp"

#if defined(SIMD_ACT_HAS_AVX2) && defined(_MSC_VER)
#include <intrin.h>
#endif

namespace simd_act {
namespace {
bool detect_avx2() noexcept {
#if !defined(SIMD_ACT_HAS_AVX2)
    return false;
#elif defined(_MSC_VER)
    int regs[4]{};
    __cpuid(regs, 0);
    if (regs[0] < 7) return false;
    __cpuidex(regs, 1, 0);
    constexpr int required = (1 << 12) | (1 << 27) | (1 << 28); // FMA, OSXSAVE, AVX
    if ((regs[2] & required) != required || (_xgetbv(0) & 6) != 6) return false;
    __cpuidex(regs, 7, 0);
    return (regs[1] & (1 << 5)) != 0;
#else
    // Compiler CPUID helpers also check OS support for saving YMM registers.
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#endif
}
} // namespace

Backend resolve(Backend requested) noexcept {
    if (requested == Backend::Scalar) return Backend::Scalar;
    static const bool vector_ready = detect_avx2();
    return vector_ready ? Backend::AVX2 : Backend::Scalar;
}

bool available(Backend requested) noexcept {
    return requested == Backend::Auto || resolve(requested) == requested;
}

namespace detail {
template<Element T>
void run(Op op, Layout layout, const T* x, const T* up, T* out,
         std::size_t n, Backend backend) noexcept {
    if (n == 0) return;
#ifdef SIMD_ACT_HAS_AVX2
    if (resolve(backend) == Backend::AVX2)
        return avx2(op, layout, x, up, out, n);
#else
    (void)backend;
#endif
    scalar(op, layout, x, up, out, n);
}

template void run<float>(Op, Layout, const float*, const float*, float*, std::size_t, Backend) noexcept;
template void run<bf16>(Op, Layout, const bf16*, const bf16*, bf16*, std::size_t, Backend) noexcept;
} // namespace detail
} // namespace simd_act
