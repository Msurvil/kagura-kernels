#include "detail.hpp"

#include <array>
#if defined(WPK_HAS_AVX2) && defined(_MSC_VER)
#include <intrin.h>
#endif

namespace wpk {
namespace {

constexpr auto crc_table = [] {
    std::array<std::uint32_t, 256> table{};
    for (std::uint32_t i = 0; i < table.size(); ++i) {
        auto v = i;
        for (int bit = 0; bit < 8; ++bit)
            v = (v >> 1) ^ ((v & 1) ? 0x82f63b78u : 0u);
        table[i] = v;
    }
    return table;
}();

bool detect() noexcept {
#if !defined(WPK_HAS_AVX2)
    return false;
#elif defined(_MSC_VER)
    int info[4]{};
    __cpuid(info, 0);
    if (info[0] < 7) return false;
    __cpuidex(info, 1, 0);
    constexpr int required = (1 << 20) | (1 << 27) | (1 << 28);
    if ((info[2] & required) != required || (_xgetbv(0) & 6) != 6) return false;
    __cpuidex(info, 7, 0);
    return (info[1] & (1 << 5)) != 0;
#else
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("sse4.2");
#endif
}

} // namespace

bool avx2_available() noexcept {
    static const bool available = detect();
    return available;
}

std::uint32_t crc32c(std::span<const std::byte> bytes, Backend backend) noexcept {
#ifdef WPK_HAS_AVX2
    if (backend == Backend::automatic && avx2_available()) return detail::crc_avx2(bytes);
#else
    (void)backend;
#endif
    std::uint32_t crc = 0xffffffffu;
    for (auto b : bytes) crc = (crc >> 8) ^ crc_table[(crc ^ std::to_integer<unsigned>(b)) & 255];
    return ~crc;
}

} // namespace wpk
