#include "kernels.hpp"

#include <cstring>
#include <limits>

#if defined(FP_CVT_HAS_AVX2)
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#include <immintrin.h>
#endif
#endif

namespace fp_cvt {
namespace {

#if defined(FP_CVT_HAS_AVX2)
struct registers {
    unsigned eax, ebx, ecx, edx;
};

registers cpuid(unsigned leaf) noexcept {
#if defined(_MSC_VER)
    int r[4];
    __cpuidex(r, static_cast<int>(leaf), 0);
    return {static_cast<unsigned>(r[0]), static_cast<unsigned>(r[1]),
            static_cast<unsigned>(r[2]), static_cast<unsigned>(r[3])};
#else
    registers r;
    __cpuid_count(leaf, 0, r.eax, r.ebx, r.ecx, r.edx);
    return r;
#endif
}

#if !defined(_MSC_VER)
__attribute__((target("xsave")))
#endif
unsigned long long xcr0() noexcept {
    return _xgetbv(0);
}

bool detect_avx2() noexcept {
    if (cpuid(0).eax < 7) return false;
    // XSAVE, OSXSAVE, AVX and F16C. Only read XCR0 after the OS check.
    constexpr unsigned required = 0xfu << 26;
    return (cpuid(1).ecx & required) == required &&
           (xcr0() & 6) == 6 && (cpuid(7).ebx & (1u << 5)) != 0;
}
#endif

} // namespace

bool avx2_available() noexcept {
#if defined(FP_CVT_HAS_AVX2)
    static const bool supported = detect_avx2();
    return supported;
#else
    return false;
#endif
}

bool convert(format from, const void* source, format to, void* destination,
             std::size_t count, backend path) noexcept {
    const auto input_size = width(from);
    const auto output_size = width(to);
    constexpr auto max_bytes = (std::numeric_limits<std::size_t>::max)();
    if (input_size == 0 || output_size == 0 ||
        count > max_bytes / input_size || count > max_bytes / output_size) return false;

    if (path != backend::automatic && path != backend::scalar && path != backend::avx2) return false;
    const bool vectorized = path != backend::scalar && avx2_available();
    if (path == backend::avx2 && !vectorized) return false;

    if (count == 0) return true;
    if (!source || !destination) return false;
    if (from == to) {
        if (source != destination) std::memcpy(destination, source, count * input_size);
    } else {
        const auto* kernels = &detail::scalar_kernels;
#if defined(FP_CVT_HAS_AVX2)
        if (vectorized && count >= 8) kernels = &detail::avx2_kernels;
#endif
        const auto fn = (*kernels)[static_cast<unsigned>(from)][static_cast<unsigned>(to)];
        fn(source, destination, count);
    }
    return true;
}

} // namespace fp_cvt
