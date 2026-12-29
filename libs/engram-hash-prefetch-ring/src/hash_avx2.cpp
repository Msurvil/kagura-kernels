// SPDX-License-Identifier: MIT
#include "hash_kernel.hpp"

#include <bit>
#include <immintrin.h>

namespace engram::detail {
namespace {

struct Avx2 {
    using Value = __m256i;
    static constexpr std::size_t width = 4;

    static Value load(const std::uint64_t* ptr) noexcept {
        return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ptr));
    }
    static void store(std::uint64_t* ptr, Value x) noexcept {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(ptr), x);
    }
    static Value broadcast(std::uint64_t x) noexcept {
        return _mm256_set1_epi64x(std::bit_cast<std::int64_t>(x));
    }
    static Value add(Value a, Value b) noexcept { return _mm256_add_epi64(a, b); }
    template<int Bits>
    static Value fold(Value x) noexcept {
        return _mm256_xor_si256(x, _mm256_srli_epi64(x, Bits));
    }
    static Value multiply(Value a, Value b) noexcept {
        // AVX2 only multiplies 32-bit halves. The high-high term vanishes modulo 2^64.
        const auto lo = _mm256_mul_epu32(a, b);
        const auto cross = add(_mm256_mul_epu32(_mm256_srli_epi64(a, 32), b),
                               _mm256_mul_epu32(a, _mm256_srli_epi64(b, 32)));
        return add(lo, _mm256_slli_epi64(cross, 32));
    }
};

} // namespace

void advance_avx2(RollingState& state, HashFrame& frame, std::uint32_t token,
                  std::size_t length, std::size_t heads) noexcept {
    advance<Avx2>(state, frame, token, length, heads);
}

} // namespace engram::detail
