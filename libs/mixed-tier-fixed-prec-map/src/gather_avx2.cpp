#include "internal.hpp"

#include <bit>
#include <cstring>
#include <immintrin.h>

namespace fpm::detail {
namespace {

template<int Bits>
void gather(const int* words, std::uint32_t experts, const Expert* keys, Tier* results,
            std::size_t count) noexcept {
    static_assert(sizeof(Expert) == 8 && offsetof(Expert, expert_id) == 4);
    const auto stride = _mm256_set1_epi32(std::bit_cast<int>(experts));
    const auto mask = _mm256_set1_epi32((1 << Bits) - 1);
    const auto group = _mm256_setr_epi32(0, 2, 4, 6, 1, 3, 5, 7);
    for (std::size_t i = 0; i < count; i += 8) {
        __m256i a, b;
        std::memcpy(&a, keys + i, sizeof(a));
        std::memcpy(&b, keys + i + 4, sizeof(b));
        // Group each four pairs by field, then join corresponding halves.
        a = _mm256_permutevar8x32_epi32(a, group);
        b = _mm256_permutevar8x32_epi32(b, group);
        const auto layers = _mm256_permute2x128_si256(a, b, 0x20);
        const auto ids = _mm256_permute2x128_si256(a, b, 0x31);
        const auto indices = _mm256_add_epi32(_mm256_mullo_epi32(layers, stride), ids);
        const auto offsets = _mm256_srli_epi32(indices, Bits == 2 ? 4 : 3);
        const auto packed = _mm256_i32gather_epi32(words, offsets, 4);
        const auto shifts = _mm256_and_si256(_mm256_slli_epi32(indices, Bits == 2 ? 1 : 2),
                                              _mm256_set1_epi32(31));
        const auto tiers = _mm256_and_si256(_mm256_srlv_epi32(packed, shifts), mask);
        const auto halves = _mm_packus_epi32(_mm256_castsi256_si128(tiers),
                                              _mm256_extracti128_si256(tiers, 1));
        const auto bytes = _mm_packus_epi16(halves, halves);
        std::memcpy(results + i, &bytes, 8);
    }
}

} // namespace

void gather_avx2(const int* words, std::uint32_t experts, std::uint8_t bits,
                 const Expert* keys, Tier* results, std::size_t count) noexcept {
    if (bits == 2) {
        gather<2>(words, experts, keys, results, count);
    } else {
        gather<4>(words, experts, keys, results, count);
    }
}

} // namespace fpm::detail
