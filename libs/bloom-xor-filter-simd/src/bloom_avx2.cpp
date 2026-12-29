// SPDX-License-Identifier: MIT
#include "bloom_avx2.hpp"

#ifdef BXF_X86_AVX2
#include <cstring>
#include <immintrin.h>

#if defined(_MSC_VER)
#define BXF_AVX2 // This translation unit alone is compiled with /arch:AVX2.
#else
#define BXF_AVX2 __attribute__((target("avx2")))
#endif

namespace bxf::detail {
namespace {

struct Masks {
    __m256i low;
    __m256i high;
};

BXF_AVX2 inline Masks masks(std::uint64_t hash) noexcept {
    __m128i bytes = _mm_setzero_si128();
    std::memcpy(&bytes, &hash, sizeof(hash));
    const auto offsets = _mm256_and_si256(_mm256_cvtepu8_epi32(bytes), _mm256_set1_epi32(63));
    const auto ones = _mm256_set1_epi32(1);
    // VPSLLVD returns zero for a shift >= 32, including unsigned underflow.
    return {_mm256_sllv_epi32(ones, offsets),
            _mm256_sllv_epi32(ones, _mm256_sub_epi32(offsets, _mm256_set1_epi32(32)))};
}

} // namespace

BXF_AVX2 void insert_avx2(std::uint32_t* words, std::uint64_t hash) noexcept {
    const auto [low, high] = masks(hash);
    auto* line = reinterpret_cast<__m256i*>(words);
    _mm256_store_si256(line, _mm256_or_si256(_mm256_load_si256(line), low));
    _mm256_store_si256(line + 1, _mm256_or_si256(_mm256_load_si256(line + 1), high));
}

BXF_AVX2 bool contains_avx2(const std::uint32_t* words, std::uint64_t hash) noexcept {
    const auto [low, high] = masks(hash);
    const auto* line = reinterpret_cast<const __m256i*>(words);
    const auto missing = _mm256_or_si256(_mm256_andnot_si256(_mm256_load_si256(line), low),
                                         _mm256_andnot_si256(_mm256_load_si256(line + 1), high));
    return _mm256_testz_si256(missing, missing) != 0;
}

} // namespace bxf::detail
#endif
