#include "detail.hpp"

#include <stdexcept>

#if defined(DORA_HAS_AVX2) && defined(_MSC_VER)
#include <intrin.h>
#endif

namespace dora {

bool avx2_available() noexcept {
#if defined(DORA_HAS_AVX2) && defined(_MSC_VER)
    static const bool supported = [] {
        int regs[4]{};
        __cpuid(regs, 0);
        if (regs[0] < 7) return false;
        __cpuidex(regs, 1, 0);
        constexpr int required = (1 << 12) | (1 << 27) | (1 << 28);
        if ((regs[2] & required) != required || (_xgetbv(0) & 6) != 6) return false;
        __cpuidex(regs, 7, 0);
        return (regs[1] & (1 << 5)) != 0;
    }();
    return supported;
#elif defined(DORA_HAS_AVX2)
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#else
    return false;
#endif
}

const detail::Kernels& detail::select(Backend backend) {
    switch (backend) {
    case Backend::automatic:
    case Backend::scalar:
#if defined(DORA_HAS_AVX2)
        if (avx2_available())
            return backend == Backend::scalar ? native_scalar() : vectorized();
#endif
        return portable();
    case Backend::avx2:
#if defined(DORA_HAS_AVX2)
        if (avx2_available()) return vectorized();
#endif
        throw std::runtime_error("AVX2 and FMA are unavailable");
    }
    throw std::invalid_argument("unknown backend");
}

} // namespace dora
