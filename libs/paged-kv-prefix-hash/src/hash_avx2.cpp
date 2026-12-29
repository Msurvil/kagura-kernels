// SPDX-License-Identifier: MIT
#include "hash_detail.hpp"

#include <cstring>
#include <immintrin.h>

namespace paged_kv::detail {
namespace {

template<int bits>
inline __m256i rotate(__m256i x) noexcept {
    return _mm256_or_si256(_mm256_slli_epi64(x, bits), _mm256_srli_epi64(x, 64 - bits));
}

inline __m256i load(const void* ptr) noexcept {
    __m256i v;
    std::memcpy(&v, ptr, sizeof(v));
    return v;
}

} // namespace

BlockHash128 hash_avx2(BlockHash128 parent, std::span<const Token> tokens,
                       std::uint64_t salt) noexcept {
    auto a = load(initial_a.data());
    auto b = load(initial_b.data());
    for (std::size_t i = 0; i < tokens.size(); i += 8) {
        const auto pairs = load(tokens.data() + i);
        const auto x = _mm256_xor_si256(a, pairs);
        const auto y = _mm256_add_epi64(b, pairs);
        // mul_epu32 widens the low 32 bits of each 64-bit lane.
        a = _mm256_add_epi64(rotate<27>(x), _mm256_mul_epu32(y, _mm256_srli_epi64(x, 32)));
        b = _mm256_xor_si256(rotate<39>(y), _mm256_mul_epu32(x, _mm256_srli_epi64(y, 32)));
    }
    Lanes lower, upper;
    std::memcpy(lower.data(), &a, sizeof(a));
    std::memcpy(upper.data(), &b, sizeof(b));
    return finish(lower, upper, parent, tokens.size(), salt);
}

} // namespace paged_kv::detail
