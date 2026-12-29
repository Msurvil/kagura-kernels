// SPDX-License-Identifier: MIT
#include "internal.hpp"

#ifdef CHECKSUM_X86_64
#include <immintrin.h>

#if defined(__GNUC__) || defined(__clang__)
#define CHECKSUM_AVX2 __attribute__((target("avx2")))
#else
#define CHECKSUM_AVX2
#endif

namespace checksum::detail {
namespace {

CHECKSUM_AVX2 inline __m256i load(const void* p) noexcept {
    return _mm256_loadu_si256(static_cast<const __m256i*>(p));
}

// Four independent instances of the scalar recurrence. shuffle_epi32 swaps
// neighboring 64-bit words inside each 128-bit half of the register.
CHECKSUM_AVX2 inline __m256i accumulate(__m256i state, __m256i words) noexcept {
    const auto product = _mm256_mul_epu32(words, _mm256_srli_epi64(words, 32));
    const auto other = _mm256_shuffle_epi32(words, _MM_SHUFFLE(1, 0, 3, 2));
    const auto sum = _mm256_add_epi64(state, other);
    const auto rotated = _mm256_or_si256(_mm256_slli_epi64(sum, 23), _mm256_srli_epi64(sum, 41));
    return _mm256_xor_si256(rotated, product);
}

} // namespace

CHECKSUM_AVX2 void stripes_avx2(Lanes& lanes, const std::byte* p, std::size_t count) noexcept {
    auto a = load(lanes.data());
    auto b = load(lanes.data() + 4);
    const auto k0 = load(keys.data());
    const auto k1 = load(keys.data() + 4);
    for (std::size_t i = 0; i < count; ++i, p += 64) {
        a = accumulate(a, _mm256_xor_si256(load(p), k0));
        b = accumulate(b, _mm256_xor_si256(load(p + 32), k1));
    }
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(lanes.data()), a);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(lanes.data() + 4), b);
}

} // namespace checksum::detail
#endif
