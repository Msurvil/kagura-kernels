// SPDX-License-Identifier: MIT
#include "simd.hpp"

namespace mxfp4::detail {
namespace {

__m256 finite_lanes(const float* input) noexcept {
    const auto bits = _mm256_castps_si256(_mm256_loadu_ps(input));
    const auto abs_bits = _mm256_and_si256(bits, _mm256_set1_epi32(0x7fffffff));
    const auto keep = _mm256_cmpgt_epi32(_mm256_set1_epi32(0x7f800000), abs_bits);
    return _mm256_castsi256_ps(_mm256_and_si256(bits, keep));
}

float peak_abs(__m256 a, __m256 b, __m256 c, __m256 d) noexcept {
    const auto mask = _mm256_castsi256_ps(_mm256_set1_epi32(0x7fffffff));
    const auto ab = _mm256_max_ps(_mm256_and_ps(a, mask), _mm256_and_ps(b, mask));
    const auto cd = _mm256_max_ps(_mm256_and_ps(c, mask), _mm256_and_ps(d, mask));
    const auto v = _mm256_max_ps(ab, cd);
    auto x = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    x = _mm_max_ps(x, _mm_movehl_ps(x, x));
    return _mm_cvtss_f32(_mm_max_ss(x, _mm_shuffle_ps(x, x, _MM_SHUFFLE(1, 1, 1, 1))));
}

void encode(const float* input, BlockQ8_32& out) noexcept {
    const auto a = finite_lanes(input);
    const auto b = finite_lanes(input + 8);
    const auto c = finite_lanes(input + 16);
    const auto d = finite_lanes(input + 24);
    const float peak = peak_abs(a, b, c, d);
    if (peak == 0.0f) {
        out = {};
        return;
    }

    out.scale = block_scale(peak);
    const auto scale = _mm256_set1_ps(out.scale);
    const auto qa = _mm256_cvtps_epi32(_mm256_div_ps(a, scale));
    const auto qb = _mm256_cvtps_epi32(_mm256_div_ps(b, scale));
    const auto qc = _mm256_cvtps_epi32(_mm256_div_ps(c, scale));
    const auto qd = _mm256_cvtps_epi32(_mm256_div_ps(d, scale));

    // Packs saturate to [-128,127] and interleave the two 128-bit halves.
    const auto packed = _mm256_packs_epi16(_mm256_packs_epi32(qa, qb), _mm256_packs_epi32(qc, qd));
    const auto clamped = _mm256_max_epi8(packed, _mm256_set1_epi8(-127));
    const auto ordered = _mm256_permutevar8x32_epi32(clamped, _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out.qs.data()), ordered);

    const auto pairs = _mm256_maddubs_epi16(_mm256_set1_epi8(1), clamped);
    out.sum = horizontal_sum(_mm256_madd_epi16(pairs, _mm256_set1_epi16(1)));
}

struct Avx2 : BiasedE2M1 {
    static std::int32_t dot(__m256i codes, const BlockQ8_32& a) noexcept {
        // |pair| <= 2 * 24 * 127, so maddubs cannot saturate.
        const auto pairs = _mm256_maddubs_epi16(codes, load(a));
        return correct(_mm256_madd_epi16(pairs, _mm256_set1_epi16(1)), a);
    }
};

}  // namespace

void quantize_avx2(const float* input, std::size_t tokens, std::size_t width,
                   std::size_t stride, BlockQ8_32* dst) noexcept {
    quantize_batch<encode>(input, tokens, width, stride, dst);
}

void apply_avx2(const BlockQ8_32* cache, std::size_t tokens, std::size_t pitch,
                const BlockMXFP4* weights, std::size_t rows, float* output) noexcept {
    apply_rows<Avx2>(cache, tokens, pitch, weights, rows, output);
}

}  // namespace mxfp4::detail
