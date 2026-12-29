#include "copy.hpp"
#include "draft_kv/ring.hpp"

#include <cstring>

#if defined(DRAFT_KV_HAS_AVX2) && defined(_MSC_VER)
#include <intrin.h>
#endif

namespace draft_kv {
namespace {

void copy_portable(std::byte* destination, const std::byte* source,
                   std::size_t bytes) noexcept {
    std::memcpy(destination, source, bytes);
}

detail::copy_function select_copy() noexcept {
#ifdef DRAFT_KV_HAS_AVX2
#ifdef _MSC_VER
    int regs[4]{};
    __cpuid(regs, 0);
    if (regs[0] < 7) {
        return copy_portable;
    }
    __cpuidex(regs, 1, 0);
    constexpr int avx_and_osxsave = (1 << 28) | (1 << 27);
    if ((regs[2] & avx_and_osxsave) != avx_and_osxsave || (_xgetbv(0) & 6) != 6) {
        return copy_portable;
    }
    __cpuidex(regs, 7, 0);
    if ((regs[1] & (1 << 5)) != 0) {
        return detail::copy_avx2;
    }
#else
    if (__builtin_cpu_supports("avx2")) {
        return detail::copy_avx2;
    }
#endif
#endif
    return copy_portable;
}

} // namespace

detail::copy_function detail::row_copier() noexcept {
    static const auto copy = select_copy();
    return copy;
}

bool avx2_enabled() noexcept {
    return detail::row_copier() != copy_portable;
}

} // namespace draft_kv
