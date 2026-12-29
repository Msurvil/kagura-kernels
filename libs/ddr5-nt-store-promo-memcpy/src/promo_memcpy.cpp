#include <ddr5/promo_memcpy.hpp>

#include <cstring>

#if defined(DDR5_AVX2_KERNELS)
#include "copy_avx2.hpp"
#if defined(_MSC_VER)
#include <intrin.h>
#endif
#endif

namespace ddr5 {

bool avx2_available() noexcept {
#if !defined(DDR5_AVX2_KERNELS)
    return false;
#elif defined(_MSC_VER)
    static const bool available = [] {
        int regs[4]{};
        __cpuid(regs, 0);
        if (regs[0] < 7) {
            return false;
        }
        __cpuidex(regs, 1, 0);
        constexpr int avx_and_osxsave = (1 << 28) | (1 << 27);
        if ((regs[2] & avx_and_osxsave) != avx_and_osxsave) {
            return false;
        }
        // XGETBV is only safe after checking OSXSAVE. Require XMM and YMM state.
        if ((_xgetbv(0) & 6) != 6) {
            return false;
        }
        __cpuidex(regs, 7, 0);
        return (regs[1] & (1 << 5)) != 0;
    }();
    return available;
#else
    // GCC and Clang include the OS vector-state check in this feature bit.
    return __builtin_cpu_supports("avx2") != 0;
#endif
}

void* copy_nt(void* dst, const void* src, std::size_t bytes) noexcept {
#if defined(DDR5_AVX2_KERNELS)
    if (bytes >= preferred_alignment && dst != src && avx2_available()) {
        detail::stream_avx2(static_cast<std::byte*>(dst),
                            static_cast<const std::byte*>(src), bytes);
        return dst;
    }
#endif
    return copy_memcpy(dst, src, bytes);
}

void* copy_regular(void* dst, const void* src, std::size_t bytes) noexcept {
#if defined(DDR5_AVX2_KERNELS)
    if (bytes >= 32 && dst != src && avx2_available()) {
        detail::regular_avx2(static_cast<std::byte*>(dst),
                             static_cast<const std::byte*>(src), bytes);
        return dst;
    }
#endif
    return copy_memcpy(dst, src, bytes);
}

void* copy_memcpy(void* dst, const void* src, std::size_t bytes) noexcept {
    if (bytes == 0 || dst == src) {
        return dst;
    }
    return std::memcpy(dst, src, bytes);
}

} // namespace ddr5
