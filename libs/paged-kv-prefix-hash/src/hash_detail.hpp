// SPDX-License-Identifier: MIT
#pragma once

#include <paged_kv/prefix_hash.hpp>

#include <array>
#include <bit>

namespace paged_kv::detail {

constexpr bool valid_page_size(std::size_t n) noexcept {
    return n == 16 || n == 32 || n == 64;
}

using Lanes = std::array<std::uint64_t, 4>;
inline constexpr Lanes initial_a{0x4ad576f98bd37149ULL, 0x95e4f2bb38a61dc7ULL,
                                 0xd71b053c2a9f846dULL, 0x37ab1eb2cda95f83ULL};
inline constexpr Lanes initial_b{0x65b4ed913f7cda2bULL, 0xaf1387fe69cd4025ULL,
                                 0x259f05b7dea4bc13ULL, 0xe853cb34a1597f69ULL};

inline std::uint64_t diffuse(std::uint64_t x) noexcept {
    x = (x ^ (x >> 31)) * 0xb137d4ad29c695ebULL;
    x = (x ^ (x >> 27)) * 0x95dc73e5df17a9b5ULL;
    return x ^ (x >> 32);
}

// Domain-separate page lengths and mix the chain only after the independent
// lane work. For fixed lane contents and salt, the parent transform is bijective.
inline BlockHash128 finish(const Lanes& a, const Lanes& b, BlockHash128 parent,
                           std::size_t size, std::uint64_t salt) noexcept {
    using std::rotl;
    const auto u = (a[0] + rotl(a[1], 11)) ^ (rotl(a[2], 33) + rotl(a[3], 51));
    const auto v = (b[0] ^ rotl(b[1], 23)) + (rotl(b[2], 19) ^ rotl(b[3], 45));
    std::uint64_t x = u ^ parent.lo ^ (salt * 0xd689c23f41a58b97ULL);
    std::uint64_t y = v ^ parent.hi ^ (rotl(salt, 31) + size * 0x706b95cb4f21e8adULL);
    x += rotl(y, 17);
    y ^= rotl(x, 41);
    x = diffuse(x);
    y = diffuse(y);
    x += rotl(y, 25);
    y ^= rotl(x, 31);
    return {x, y};
}

#ifdef PAGED_KV_HAS_AVX2
BlockHash128 hash_avx2(BlockHash128, std::span<const Token>, std::uint64_t) noexcept;
#endif

} // namespace paged_kv::detail
