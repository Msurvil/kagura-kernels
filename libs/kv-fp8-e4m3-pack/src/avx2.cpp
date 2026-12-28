// SPDX-License-Identifier: MIT
#include "kernels.hpp"

#include <immintrin.h>

namespace kv_fp8::detail {
namespace {

__m256i magnitude(__m256 values) noexcept {
    return _mm256_and_si256(_mm256_castps_si256(values), _mm256_set1_epi32(0x7fffffff));
}

float find_scale(const float* input, std::size_t count) noexcept {
    auto peak = _mm256_setzero_si256();
    const auto infinity = _mm256_set1_epi32(0x7f800000);
    for (std::size_t i = 0; i < count; i += 8) {
        const auto mag = magnitude(_mm256_loadu_ps(input + i));
        const auto finite = _mm256_cmpgt_epi32(infinity, mag);
        peak = _mm256_max_epi32(peak, _mm256_and_si256(mag, finite));
    }
    auto pair = _mm_max_epi32(_mm256_castsi256_si128(peak), _mm256_extracti128_si256(peak, 1));
    pair = _mm_max_epi32(pair, _mm_srli_si128(pair, 8));
    pair = _mm_max_epi32(pair, _mm_srli_si128(pair, 4));
    return block_scale(_mm_cvtss_f32(_mm_castsi128_ps(pair)));
}

__m128i encode_eight(__m256 values) noexcept {
    const auto one = _mm256_set1_epi32(1);
    const auto abs_bits = magnitude(values);
    const auto nan = _mm256_cmpgt_epi32(abs_bits, _mm256_set1_epi32(0x7f800000));
    const auto mag = _mm256_min_epi32(abs_bits, _mm256_set1_epi32(0x43e00000));
    const auto sign = _mm256_and_si256(_mm256_srli_epi32(_mm256_castps_si256(values), 24),
                                       _mm256_set1_epi32(0x80));

    // Normal lanes retain the rebased exponent. Subnormals shift the implicit
    // leading one into the fraction. AVX2 shifts by >= 32 yield zero.
    const auto rebased = _mm256_sub_epi32(mag, _mm256_set1_epi32(120 << 23));
    const auto sig = _mm256_or_si256(_mm256_and_si256(mag, _mm256_set1_epi32(0x7fffff)),
                                     _mm256_set1_epi32(0x800000));
    const auto sub = _mm256_cmpgt_epi32(_mm256_set1_epi32(0x3c800000), mag);
    const auto value = _mm256_blendv_epi8(rebased, sig, sub);
    const auto shift = _mm256_max_epi32(_mm256_set1_epi32(20),
        _mm256_sub_epi32(_mm256_set1_epi32(141), _mm256_srli_epi32(mag, 23)));

    const auto odd = _mm256_and_si256(_mm256_srlv_epi32(value, shift), one);
    const auto half = _mm256_srli_epi32(_mm256_sllv_epi32(one, shift), 1);
    const auto bias = _mm256_add_epi32(_mm256_sub_epi32(half, one), odd);
    const auto rounded = _mm256_srlv_epi32(_mm256_add_epi32(value, bias), shift);
    // The saturated magnitude is 0x7e. Set its low bit for NaN.
    const auto codes = _mm256_or_si256(sign, _mm256_sub_epi32(rounded, nan));
    const auto words = _mm_packus_epi32(_mm256_castsi256_si128(codes),
                                        _mm256_extracti128_si256(codes, 1));
    return _mm_packus_epi16(words, words);
}

__m256 decode_eight(const std::uint8_t* input, __m256 scale) noexcept {
    const auto bytes = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(input));
    const auto codes = _mm256_cvtepi8_epi32(bytes);
    const auto sign = _mm256_and_ps(_mm256_castsi256_ps(codes), _mm256_set1_ps(-0.0f));
    const auto mag = _mm256_and_si256(codes, _mm256_set1_epi32(127));

    // Rebias normals in place. Zero and all seven positive subnormals fit
    // in one register, so no lane needs a separate memory lookup.
    const auto normal = _mm256_add_epi32(_mm256_slli_epi32(mag, 20),
                                         _mm256_set1_epi32(120 << 23));
    const auto small = _mm256_permutevar8x32_ps(_mm256_loadu_ps(e4m3fn_lut.data()), mag);
    const auto sub = _mm256_cmpgt_epi32(_mm256_set1_epi32(8), mag);
    const auto nan = _mm256_cmpeq_epi32(mag, _mm256_set1_epi32(127));
    const auto finite = _mm256_blendv_ps(_mm256_castsi256_ps(normal), small,
                                          _mm256_castsi256_ps(sub));
    const auto decoded = _mm256_blendv_ps(finite, _mm256_set1_ps(e4m3fn_lut[127]),
                                           _mm256_castsi256_ps(nan));
    return _mm256_mul_ps(_mm256_or_ps(sign, decoded), scale);
}

} // namespace

float pack_avx2(const float* input, std::uint8_t* output, std::size_t count) noexcept {
    const float scale = find_scale(input, count);
    const auto divisor = _mm256_set1_ps(scale);
    for (std::size_t i = 0; i < count; i += 8) {
        const auto values = _mm256_div_ps(_mm256_loadu_ps(input + i), divisor);
        _mm_storel_epi64(reinterpret_cast<__m128i*>(output + i), encode_eight(values));
    }
    return scale;
}

void unpack_avx2(const std::uint8_t* input, float scale, float* output,
                 std::size_t count) noexcept {
    const auto factor = _mm256_set1_ps(scale);
    for (std::size_t i = 0; i < count; i += 8) {
        _mm256_storeu_ps(output + i, decode_eight(input + i, factor));
    }
}

float dot_avx2(const float* query, const std::uint8_t* key, float scale,
               std::size_t count) noexcept {
    const auto factor = _mm256_set1_ps(scale);
    auto sums = _mm256_setzero_ps();
    for (std::size_t i = 0; i < count; i += 8) {
        const auto decoded = decode_eight(key + i, factor);
        sums = _mm256_add_ps(sums, _mm256_mul_ps(_mm256_loadu_ps(query + i), decoded));
    }
    const auto four = _mm_add_ps(_mm256_castps256_ps128(sums), _mm256_extractf128_ps(sums, 1));
    // Swap pairs so the unused lanes repeat the same additions. Doubling
    // either high lane could otherwise overflow even when the score is finite.
    const auto two = _mm_add_ps(four, _mm_shuffle_ps(four, four, _MM_SHUFFLE(1, 0, 3, 2)));
    const auto odd = _mm_shuffle_ps(two, two, _MM_SHUFFLE(1, 1, 1, 1));
    return canonical_score(_mm_cvtss_f32(_mm_add_ss(two, odd)));
}

} // namespace kv_fp8::detail
