#if defined(_WIN32)
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#endif

#include "vnni_table_mxfp8_row_dequant.hpp"

#if defined(_MSC_VER)
#  include <intrin.h>
#elif defined(__i386__) || defined(__x86_64__)
#  include <cpuid.h>
#endif

namespace vnni_table_mxfp8 {
namespace {

bool os_avx_state() noexcept {
#if defined(_MSC_VER) && (defined(_M_IX86) || defined(_M_X64))
    int regs[4]{};
    __cpuid(regs, 1);
    if ((regs[2] & (1 << 27)) == 0 || (regs[2] & (1 << 28)) == 0) {
        return false;
    }
    return (_xgetbv(0) & 0x6u) == 0x6u;
#elif defined(__i386__) || defined(__x86_64__)
    unsigned int eax = 0;
    unsigned int ebx = 0;
    unsigned int ecx = 0;
    unsigned int edx = 0;
    if (__get_cpuid(1, &eax, &ebx, &ecx, &edx) == 0) {
        return false;
    }
    if ((ecx & (1u << 27)) == 0 || (ecx & (1u << 28)) == 0) {
        return false;
    }
    unsigned int xcr0_lo = 0;
    unsigned int xcr0_hi = 0;
    __asm__ volatile("xgetbv" : "=a"(xcr0_lo), "=d"(xcr0_hi) : "c"(0));
    (void)xcr0_hi;
    return (xcr0_lo & 0x6u) == 0x6u;
#else
    return false;
#endif
}

bool cpuid_leaf7(unsigned int subleaf, unsigned int& eax, unsigned int& ebx,
                 unsigned int& ecx, unsigned int& edx) noexcept {
#if defined(_MSC_VER) && (defined(_M_IX86) || defined(_M_X64))
    int regs[4]{};
    __cpuidex(regs, 7, static_cast<int>(subleaf));
    eax = static_cast<unsigned int>(regs[0]);
    ebx = static_cast<unsigned int>(regs[1]);
    ecx = static_cast<unsigned int>(regs[2]);
    edx = static_cast<unsigned int>(regs[3]);
    return true;
#elif defined(__i386__) || defined(__x86_64__)
    return __get_cpuid_count(7, subleaf, &eax, &ebx, &ecx, &edx) != 0;
#else
    (void)subleaf;
    (void)eax;
    (void)ebx;
    (void)ecx;
    (void)edx;
    return false;
#endif
}

}  // namespace

bool avx2_supported() noexcept {
    if (!os_avx_state()) {
        return false;
    }
    unsigned int eax = 0;
    unsigned int ebx = 0;
    unsigned int ecx = 0;
    unsigned int edx = 0;
    if (!cpuid_leaf7(0, eax, ebx, ecx, edx)) {
        return false;
    }
    return (ebx & (1u << 5)) != 0;
}

bool avxvnni_supported() noexcept {
    if (!avx2_supported()) {
        return false;
    }
    unsigned int eax = 0;
    unsigned int ebx = 0;
    unsigned int ecx = 0;
    unsigned int edx = 0;
    if (!cpuid_leaf7(1, eax, ebx, ecx, edx)) {
        return false;
    }
    return (eax & (1u << 4)) != 0 && detail::compiled_vnni_probe();
}

}  // namespace vnni_table_mxfp8
