#include "kernels.hpp"

#if defined(PREFILL_HAVE_AVX2) && defined(_MSC_VER)
#include <intrin.h>
#endif

namespace prefill {
namespace {

bool detect_avx2_fma() noexcept {
#if !defined(PREFILL_HAVE_AVX2)
    return false;
#elif defined(_MSC_VER)
    int regs[4]{};
    __cpuid(regs, 0);
    if (regs[0] < 7) {
        return false;
    }
    __cpuidex(regs, 1, 0);
    constexpr int fma_osxsave_avx = (1 << 12) | (1 << 27) | (1 << 28);
    if ((regs[2] & fma_osxsave_avx) != fma_osxsave_avx || (_xgetbv(0) & 6) != 6) {
        return false;
    }
    __cpuidex(regs, 7, 0);
    return (regs[1] & (1 << 5)) != 0;
#else
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#endif
}

} // namespace

bool avx2_fma_available() noexcept {
    static const bool available = detect_avx2_fma();
    return available;
}

const detail::Kernels* detail::select(Backend backend) noexcept {
    if (backend == Backend::scalar) {
        return &scalar;
    }
#if defined(PREFILL_HAVE_AVX2)
    if ((backend == Backend::automatic || backend == Backend::avx2_fma) && avx2_fma_available()) {
        return &avx2;
    }
#endif
    return backend == Backend::automatic ? &scalar : nullptr;
}

} // namespace prefill
