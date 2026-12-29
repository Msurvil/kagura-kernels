// SPDX-License-Identifier: MIT
#include "simd.hpp"

namespace lmhead::detail {
namespace {

// w = (w & 127) - (w & 128). Each unsigned half times two signed
// bytes fits in i16, including 2 * 128 * -128. Subtract only in i32.
struct Avx2Dot {
    __m256i low, high;

    explicit Avx2Dot(__m256i w) noexcept {
        const auto mask = _mm256_set1_epi8(-128);
        low = _mm256_andnot_si256(mask, w);
        high = _mm256_and_si256(mask, w);
    }
    __m256i operator()(__m256i x) const noexcept {
        const auto ones = _mm256_set1_epi16(1);
        const auto a = _mm256_madd_epi16(_mm256_maddubs_epi16(low, x), ones);
        const auto b = _mm256_madd_epi16(_mm256_maddubs_epi16(high, x), ones);
        return _mm256_sub_epi32(a, b);
    }
};

template<bool Quantized>
struct FloatRow {
    template<std::size_t M>
    void operator()(const Inputs& in, std::size_t v, __m256 (&acc)[M]) const noexcept {
        for (std::size_t b = 0; b < blocks_per_row; ++b) {
            const auto index = v * blocks_per_row + b;
            __m256 scale{};
            if constexpr (Quantized) scale = _mm256_set1_ps(decode_scale(in.quantized[index].scale));
            for (std::size_t j = 0; j < block_size; j += 8) {
                __m256 w;
                if constexpr (Quantized) {
                    const auto* p = in.quantized[index].codes + j;
                    const auto bytes = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p));
                    const auto q = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(bytes));
                    w = _mm256_mul_ps(q, scale);
                } else {
                    const auto* p = in.bfloat + index * block_size + j;
                    const auto bits = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
                    w = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(bits), 16));
                }
                for (std::size_t m = 0; m < M; ++m) {
                    const auto* x = in.states + m * hidden_size + b * block_size + j;
                    acc[m] = _mm256_fmadd_ps(w, _mm256_loadu_ps(x), acc[m]);
                }
            }
        }
    }
};
} // namespace

void avx2(const Inputs& in, std::size_t begin, std::size_t end, Partial* out) noexcept {
    if (in.packed_states) project_rows(in, begin, end, out, PackedRow<Avx2Dot>{});
    else if (in.quantized) project_rows(in, begin, end, out, FloatRow<true>{});
    else project_rows(in, begin, end, out, FloatRow<false>{});
}
} // namespace lmhead::detail
