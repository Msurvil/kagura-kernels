#include "l2prefetch/stream.hpp"

#include <algorithm>

#ifdef L2PREFETCH_HAS_AVX2
#include "avx2.hpp"
#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#endif
#endif

namespace l2prefetch {

bool avx2_available() noexcept {
#ifdef L2PREFETCH_HAS_AVX2
    static const bool available = [] {
#if defined(_MSC_VER) && !defined(__clang__)
        int regs[4]{};
        __cpuid(regs, 0);
        if (regs[0] < 7) {
            return false;
        }
        __cpuidex(regs, 1, 0);
        constexpr int required = (1 << 27) | (1 << 28); // OSXSAVE and AVX
        if ((regs[2] & required) != required || (_xgetbv(0) & 6) != 6) {
            return false;
        }
        __cpuidex(regs, 7, 0);
        return (regs[1] & (1 << 5)) != 0;
#else
        return __builtin_cpu_supports("avx2") != 0;
#endif
    }();
    return available;
#else
    return false;
#endif
}

std::uint64_t stream(std::span<const std::byte> data, std::size_t stride, Setting setting) {
    (void)stride_index(stride);
    if (data.size() % stride != 0) {
        throw std::invalid_argument("incomplete final block");
    }
    if (hint_name(setting.hint).empty() ||
        std::find(distances.begin(), distances.end(), setting.dist_blocks) == distances.end()) {
        throw std::invalid_argument("invalid prefetch setting");
    }
#ifdef L2PREFETCH_HAS_AVX2
    if (avx2_available()) {
        return detail::stream_avx2(data, stride, setting);
    }
#endif
    std::uint64_t sum = 0;
    for (auto value : data) {
        sum += std::to_integer<unsigned>(value);
    }
    return sum;
}

} // namespace l2prefetch
