#include "detail.hpp"

#include <cstring>

#if !defined(MXR_PORTABLE) && (defined(__x86_64__) || defined(_M_X64))
#include <immintrin.h>
#ifdef _MSC_VER
#include <intrin.h>
#endif
#endif

namespace mxr::detail {
namespace {

void copy_bytes(std::byte* out, const std::byte* in, std::size_t length) noexcept {
    std::memcpy(out, in, length);
}

#if !defined(MXR_PORTABLE) && (defined(__x86_64__) || defined(_M_X64))
bool supports_avx2() noexcept {
#ifdef _MSC_VER
    int info[4]{};
    __cpuid(info, 0);
    if (info[0] < 7) return false;
    __cpuidex(info, 1, 0);
    constexpr int mask = (1 << 27) | (1 << 28);
    if ((info[2] & mask) != mask || (_xgetbv(0) & 6) != 6) return false;
    __cpuidex(info, 7, 0);
    return (info[1] & (1 << 5)) != 0;
#else
    return __builtin_cpu_supports("avx2");
#endif
}

// Only code rows, whose lengths are multiples of 32, use this path.
#if !defined(_MSC_VER) || defined(__clang__)
__attribute__((target("avx2")))
#else
__declspec(noinline)
#endif
void copy_avx2(std::byte* out, const std::byte* in, std::size_t length) noexcept {
    for (std::size_t i = 0; i < length; i += 32) {
        const auto block = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(in + i));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i), block);
    }
    _mm256_zeroupper();
}
#endif

} // namespace

Copy select_copy(bool allow_avx2) noexcept {
#if !defined(MXR_PORTABLE) && (defined(__x86_64__) || defined(_M_X64))
    if (allow_avx2 && supports_avx2()) return copy_avx2;
#else
    (void)allow_avx2;
#endif
    return copy_bytes;
}
} // namespace mxr::detail
