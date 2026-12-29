#include <cstdint>
#include <immintrin.h>

namespace mxfp4 {

bool pack_avx2(const std::uint8_t* codes, std::uint8_t* packed) noexcept {
    const auto input = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(codes));
    if (!_mm256_testz_si256(input, _mm256_set1_epi8(-16))) return false;
    // Combine each adjacent pair with factors 1 and 16, then narrow.
    const auto pairs = _mm256_maddubs_epi16(input, _mm256_set1_epi16(0x1001));
    const auto bytes = _mm_packus_epi16(_mm256_castsi256_si128(pairs),
                                        _mm256_extracti128_si256(pairs, 1));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(packed), bytes);
    return true;
}

void unpack_avx2(const std::uint8_t* packed, std::uint8_t* codes) noexcept {
    const auto bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(packed));
    const auto pairs = _mm256_cvtepu8_epi16(bytes);
    const auto spread = _mm256_or_si256(pairs, _mm256_slli_epi16(pairs, 4));
    const auto result = _mm256_and_si256(spread, _mm256_set1_epi8(15));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(codes), result);
}

} // namespace mxfp4
