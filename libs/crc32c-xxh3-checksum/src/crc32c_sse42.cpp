// SPDX-License-Identifier: MIT
#include "internal.hpp"

#ifdef CHECKSUM_X86_64
#include "gf2.hpp"
#include <nmmintrin.h>

#if defined(__GNUC__) || defined(__clang__)
#define CHECKSUM_SSE42 __attribute__((target("sse4.2")))
#else
#define CHECKSUM_SSE42
#endif

namespace checksum::detail {
namespace {

// Expand a fixed-length GF(2) map into four byte lookups so each merge
// takes constant time, independent of the number of bytes per stream.
template<std::size_t Bytes>
constexpr auto make_shift() noexcept {
    static_assert(std::has_single_bit(Bytes));
    Matrix m = byte_matrix();
    for (std::size_t n = 1; n < Bytes; n *= 2) {
        m = square(m);
    }
    std::array<std::array<std::uint32_t, 256>, 4> tables{};
    for (unsigned i = 0; i < 4; ++i) {
        for (unsigned bit = 0; bit < 8; ++bit) {
            const unsigned mask = 1u << bit;
            for (unsigned j = 0; j < mask; ++j) {
                tables[i][j + mask] = tables[i][j] ^ m[8 * i + bit];
            }
        }
    }
    return tables;
}

template<std::size_t Bytes>
std::uint32_t shift(std::uint32_t r) noexcept {
    static constexpr auto table = make_shift<Bytes>();
    return table[0][r & 255] ^ table[1][(r >> 8) & 255] ^
           table[2][(r >> 16) & 255] ^ table[3][r >> 24];
}

template<std::size_t Bytes>
CHECKSUM_SSE42 std::uint32_t triples(std::uint32_t state, const std::byte*& p,
                                     std::size_t& remaining) noexcept {
    while (remaining >= 3 * Bytes) {
        // Only the first stream inherits the prefix. The two zero-seeded
        // remainders can be XORed into the advanced prefix in order.
        std::uint64_t a = state, b = 0, c = 0;
        for (std::size_t i = 0; i < Bytes; i += 8) {
            a = _mm_crc32_u64(a, read_le<std::uint64_t>(p + i));
            b = _mm_crc32_u64(b, read_le<std::uint64_t>(p + i + Bytes));
            c = _mm_crc32_u64(c, read_le<std::uint64_t>(p + i + 2 * Bytes));
        }
        state = shift<Bytes>(static_cast<std::uint32_t>(a)) ^ static_cast<std::uint32_t>(b);
        state = shift<Bytes>(state) ^ static_cast<std::uint32_t>(c);
        p += 3 * Bytes;
        remaining -= 3 * Bytes;
    }
    return state;
}

} // namespace

CHECKSUM_SSE42 std::uint32_t crc_sse42(std::uint32_t state, const std::byte* p,
                                      std::size_t size) noexcept {
    state = triples<1024>(state, p, size);
    state = triples<256>(state, p, size);
    std::uint64_t r = state;
    while (size >= 8) {
        r = _mm_crc32_u64(r, read_le<std::uint64_t>(p));
        p += 8;
        size -= 8;
    }
    state = static_cast<std::uint32_t>(r);
    if (size & 4) {
        state = _mm_crc32_u32(state, read_le<std::uint32_t>(p));
        p += 4;
    }
    if (size & 2) {
        state = _mm_crc32_u16(state, read_le<std::uint16_t>(p));
        p += 2;
    }
    if (size & 1) {
        state = _mm_crc32_u8(state, std::to_integer<std::uint8_t>(*p));
    }
    return state;
}

} // namespace checksum::detail
#endif
