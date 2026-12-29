// SPDX-License-Identifier: MIT
#pragma once

#include <checksum/checksum.hpp>

#include <bit>
#include <cstring>

#if defined(CHECKSUM_ENABLE_X86) && (defined(__x86_64__) || defined(_M_X64)) && !defined(_M_ARM64EC)
#define CHECKSUM_X86_64 1
#endif

namespace checksum::detail {

template<class T>
inline T read_le(const std::byte* p) noexcept {
    T value;
    if constexpr (std::endian::native == std::endian::little) {
        std::memcpy(&value, p, sizeof(T));
    } else {
        value = 0;
        for (std::size_t i = 0; i < sizeof(T); ++i) {
            value |= static_cast<T>(std::to_integer<std::uint64_t>(p[i]) << (8 * i));
        }
    }
    return value;
}

using Lanes = std::array<std::uint64_t, 8>;

// Fractional parts of square roots of successive primes, rounded down
// to 64 bits and made odd.
inline constexpr Lanes keys{
    0x6a09e667f3bcc909ULL, 0xbb67ae8584caa73bULL,
    0x3c6ef372fe94f82bULL, 0xa54ff53a5f1d36f1ULL,
    0x510e527fade682d1ULL, 0x9b05688c2b3e6c1fULL,
    0x1f83d9abfb41bd6bULL, 0x5be0cd19137e2179ULL,
};

#ifdef CHECKSUM_X86_64
std::uint32_t crc_sse42(std::uint32_t state, const std::byte* data, std::size_t size) noexcept;
void stripes_avx2(Lanes& lanes, const std::byte* data, std::size_t count) noexcept;
#endif

} // namespace checksum::detail
