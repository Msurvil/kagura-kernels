#include "kernels.hpp"

#include <immintrin.h>
#include <cstring>

namespace moe_quant::detail {
namespace {

inline __m256 load_eight(const float* src) noexcept {
    return _mm256_loadu_ps(src);
}

inline __m256 load_eight(const BFloat16* src) noexcept {
    const auto bits = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src));
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(bits), 16));
}

inline __m256i magnitude(__m256 x) noexcept {
    return _mm256_and_si256(_mm256_castps_si256(x), _mm256_set1_epi32(0x7fffffff));
}

inline int max_lane(__m256i values) noexcept {
    auto x = _mm_max_epi32(_mm256_castsi256_si128(values), _mm256_extracti128_si256(values, 1));
    x = _mm_max_epi32(x, _mm_srli_si128(x, 8));
    x = _mm_max_epi32(x, _mm_srli_si128(x, 4));
    return _mm_cvtsi128_si32(x);
}

inline __m256i quantize_eight(__m256 x, __m256 multiplier) noexcept {
    // Around 1.5 * 2^23 adjacent floats are exactly one unit apart. FMA rounds
    // the product directly to that grid, including halfway ties to even.
    const auto bias = _mm256_set1_ps(0x1.8p23f);
    const auto rounded = _mm256_fmadd_ps(x, multiplier, bias);
    return _mm256_sub_epi32(_mm256_castps_si256(rounded), _mm256_castps_si256(bias));
}

template<class T>
inline void full_block(const T* src, Block32& output) noexcept {
    const auto x0 = load_eight(src);
    const auto x1 = load_eight(src + 8);
    const auto x2 = load_eight(src + 16);
    const auto x3 = load_eight(src + 24);
    // Positive binary32 bit patterns are ordered by magnitude, with every
    // infinity and NaN above all finite numbers. Detect both in the reduction.
    const auto p01 = _mm256_max_epi32(magnitude(x0), magnitude(x1));
    const auto p23 = _mm256_max_epi32(magnitude(x2), magnitude(x3));
    const int peak_bits = max_lane(_mm256_max_epi32(p01, p23));
    if (peak_bits < std::bit_cast<int>(tiny_peak) || peak_bits >= 0x7f800000) {
        if (peak_bits == 0) {
            output.q.fill(0);
            output.uint8_offset.fill(128);
            output.sum_i32 = 0;
            output.scale_f32 = 0;
        } else {
            scalar_block(src, block_size, output);
        }
        return;
    }

    const float peak = std::bit_cast<float>(peak_bits);
    const auto multiplier = _mm256_set1_ps(127.0f / peak);
    output.scale_f32 = peak / 127.0f;
    const auto q01 = _mm256_packs_epi32(quantize_eight(x0, multiplier),
                                        quantize_eight(x1, multiplier));
    const auto q23 = _mm256_packs_epi32(quantize_eight(x2, multiplier),
                                        quantize_eight(x3, multiplier));
    // Both packing instructions work independently in the two 128-bit halves.
    const auto order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    const auto q = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(q01, q23), order);
    const auto offset = _mm256_xor_si256(q, _mm256_set1_epi8(-128));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(output.q.data()), q);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(output.uint8_offset.data()), offset);

    const auto partial = _mm256_sad_epu8(offset, _mm256_setzero_si256());
    const auto halves = _mm_add_epi32(_mm256_castsi256_si128(partial),
                                      _mm256_extracti128_si256(partial, 1));
    const auto sum = _mm_add_epi32(halves, _mm_srli_si128(halves, 8));
    output.sum_i32 = _mm_cvtsi128_si32(sum) - 32 * 128;
}

template<class T>
inline void block(const T* src, std::size_t count, Block32& output) noexcept {
    if (count == block_size) {
        full_block(src, output);
    } else {
        alignas(32) T padded[block_size]{};
        if (count != 0) std::memcpy(padded, src, count * sizeof(T));
        full_block(padded, output);
    }
}

} // namespace

void avx2_block(const float* input, std::size_t count, Block32& output) noexcept {
    block(input, count, output);
}

void avx2_block(const BFloat16* input, std::size_t count, Block32& output) noexcept {
    block(input, count, output);
}

} // namespace moe_quant::detail
