#include "hash.hpp"

#include <array>
#include <bit>
#include <cstring>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#ifdef _MSC_VER
#include <intrin.h>
#endif
#endif

namespace kv::detail {
namespace {
using U64 = std::uint64_t;
using U32 = std::uint32_t;

constexpr auto crc_table = [] {
    std::array<U32, 256> result{};
    for (U32 i = 0; i < 256; ++i) {
        U32 value = i;
        for (int j = 0; j < 8; ++j)
            value = (value >> 1) ^ ((value & 1) ? 0x82f63b78U : 0);
        result[i] = value;
    }
    return result;
}();

U32 portable_crc(std::span<const std::byte> bytes) noexcept {
    U32 value = ~0U;
    for (auto b : bytes)
        value = crc_table[(value ^ std::to_integer<U32>(b)) & 255] ^ (value >> 8);
    return ~value;
}

#if defined(__x86_64__) || defined(_M_X64)
bool has_crc() noexcept {
#ifdef _MSC_VER
    int caps[4]{};
    __cpuid(caps, 1);
    return (caps[2] & (1 << 20)) != 0;
#else
    return __builtin_cpu_supports("sse4.2");
#endif
}

#ifndef _MSC_VER
__attribute__((target("sse4.2")))
#endif
U32 hardware_crc(std::span<const std::byte> bytes) noexcept {
    U64 value = ~0U;
    while (bytes.size() >= 8) {
        U64 word;
        std::memcpy(&word, bytes.data(), 8);
        value = _mm_crc32_u64(value, word);
        bytes = bytes.subspan(8);
    }
    U32 tail = static_cast<U32>(value);
    for (auto b : bytes)
        tail = _mm_crc32_u8(tail, std::to_integer<unsigned char>(b));
    return ~tail;
}
#endif

// XXH3's fixed default secret, written as little-endian numeric words.
constexpr U64 secret_words[] = {
    0xbe4ba423396cfeb8ULL, 0x1cad21f72c81017cULL, 0xdb979083e96dd4deULL, 0x1f67b3b7a4a44072ULL,
    0x78e5c0cc4ee679cbULL, 0x2172ffcc7dd05a82ULL, 0x8e2443f7744608b8ULL, 0x4c263a81e69035e0ULL,
    0xcb00c391bb52283cULL, 0xa32e531b8b65d088ULL, 0x4ef90da297486471ULL, 0xd8acdea946ef1938ULL,
    0x3f349ce33f76faa8ULL, 0x1d4f0bc7c7bbdcf9ULL, 0x3159b4cd4be0518aULL, 0x647378d9c97e9fc8ULL,
    0xc3ebd33483acc5eaULL, 0xeb6313faffa081c5ULL, 0x49daf0b751dd0d17ULL, 0x9e68d429265516d3ULL,
    0xfca1477d58be162bULL, 0xce31d07ad1b8f88fULL, 0x280416958f3acb45ULL, 0x7e404bbbcafbd7afULL
};
constexpr auto secret = [] {
    std::array<std::byte, 192> bytes{};
    for (std::size_t i = 0; i < bytes.size(); ++i)
        bytes[i] = std::byte((secret_words[i / 8] >> (8 * (i % 8))) & 255);
    return bytes;
}();

U64 load64(const std::byte* p) noexcept {
    if constexpr (std::endian::native == std::endian::little) {
        U64 word;
        std::memcpy(&word, p, 8);
        return word;
    } else {
        U64 word = 0;
        for (int i = 7; i >= 0; --i)
            word = (word << 8) | std::to_integer<U64>(p[i]);
        return word;
    }
}

// XOR-fold a full 64 x 64 product, including the carry from the middle terms.
U64 fold(U64 x, U64 y) noexcept {
#ifdef __SIZEOF_INT128__
    auto product = static_cast<__uint128_t>(x) * y;
    return static_cast<U64>(product) ^ static_cast<U64>(product >> 64);
#elif defined(_M_X64)
    U64 upper;
    U64 lower = _umul128(x, y, &upper);
    return upper ^ lower;
#else
    const U64 a = U32(x), b = x >> 32, c = U32(y), d = y >> 32;
    const U64 mid = (a*c >> 32) + U32(a*d) + U32(b*c);
    return (x*y) ^ (b*d + (a*d >> 32) + (b*c >> 32) + (mid >> 32));
#endif
}

using Lanes = std::array<U64, 8>;
constexpr U64 prime1 = 0x9e3779b185ebca87ULL;
constexpr U64 prime2 = 0xc2b2ae3d27d4eb4fULL;
constexpr U32 small_prime = 0x9e3779b1U;

inline void stripe(Lanes& lanes, const std::byte* input, const std::byte* key) noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    for (int i = 0; i < 8; i += 2) {
        __m128i data, mask, total;
        std::memcpy(&data, input + 8*i, 16);
        std::memcpy(&mask, key + 8*i, 16);
        std::memcpy(&total, lanes.data() + i, 16);
        const auto mixed = _mm_xor_si128(data, mask);
        const auto products = _mm_mul_epu32(mixed, _mm_srli_epi64(mixed, 32));
        const auto swapped = _mm_shuffle_epi32(data, _MM_SHUFFLE(1, 0, 3, 2));
        total = _mm_add_epi64(total, _mm_add_epi64(swapped, products));
        std::memcpy(lanes.data() + i, &total, 16);
    }
#else
    for (int i = 0; i < 8; ++i) {
        const U64 data = load64(input + i*8);
        const U64 mixed = data ^ load64(key + i*8);
        lanes[i ^ 1] += data;
        lanes[i] += U32(mixed) * (mixed >> 32);
    }
#endif
}

U64 finish(const Lanes& lanes, int key_offset, U64 seed) noexcept {
    for (int i = 0; i < 8; i += 2) {
        const auto* k = secret.data() + key_offset + i*8;
        seed += fold(lanes[i] ^ load64(k), lanes[i+1] ^ load64(k+8));
    }
    seed ^= seed >> 37;
    seed *= 0x165667919e3779f9ULL;
    return seed ^ (seed >> 32);
}
} // namespace

std::uint32_t crc32c(std::span<const std::byte> bytes) noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    static const auto compute = has_crc() ? hardware_crc : portable_crc;
    return compute(bytes);
#else
    return portable_crc(bytes);
#endif
}

Fingerprint fingerprint(Sector page) noexcept {
    Lanes sums{0xc2b2ae3dU, prime1, prime2, 0x165667b19e3779f9ULL,
               0x85ebca77c2b2ae63ULL, 0x85ebca77U, 0x27d4eb2f165667c5ULL, small_prime};
    // Fixed 4 KiB input: three complete scramble intervals, then the final 16 stripes.
    for (int i = 0; i < 63; ++i) {
        stripe(sums, page.data() + i*64, secret.data() + (i%16)*8);
        if (i % 16 == 15) {
            for (int j = 0; j < 8; ++j)
                sums[j] = (sums[j] ^ (sums[j] >> 47) ^ secret_words[16+j]) * small_prime;
        }
    }
    stripe(sums, page.data() + 4032, secret.data() + 121);
    return {finish(sums, 11, page_size * prime1),
            finish(sums, 117, ~(page_size * prime2)), crc32c(page)};
}
} // namespace kv::detail
