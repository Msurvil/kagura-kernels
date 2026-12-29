// SPDX-License-Identifier: MIT
#include "simd.hpp"

namespace mxfp4::detail {
namespace {
MX_INLINE __m256 abs_ps(__m256 v) noexcept {
    return _mm256_andnot_ps(_mm256_set1_ps(-0.0f), v);
}

MX_INLINE __m256i quantize8(__m256 v, __m256 divisor) noexcept {
    const auto scaled = _mm256_mul_ps(_mm256_div_ps(v, divisor), _mm256_set1_ps(127.0f));
    return _mm256_cvttps_epi32(_mm256_round_ps(scaled,
                               _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
}

MX_INLINE void quantize(const float* x, Q8Block& out) noexcept {
    const auto a = _mm256_loadu_ps(x);
    const auto b = _mm256_loadu_ps(x + 8);
    const auto c = _mm256_loadu_ps(x + 16);
    const auto d = _mm256_loadu_ps(x + 24);
    auto peak = _mm256_max_ps(_mm256_max_ps(abs_ps(a), abs_ps(b)),
                              _mm256_max_ps(abs_ps(c), abs_ps(d)));
    peak = _mm256_max_ps(peak, _mm256_permute2f128_ps(peak, peak, 1));
    peak = _mm256_max_ps(peak, _mm256_permute_ps(peak, 0x4e));
    peak = _mm256_max_ps(peak, _mm256_permute_ps(peak, 0xb1));
    const auto invalid = _mm256_or_ps(_mm256_cmp_ps(a, b, _CMP_UNORD_Q),
                                       _mm256_cmp_ps(c, d, _CMP_UNORD_Q));
    out.scale = _mm256_movemask_ps(invalid) ? std::numeric_limits<float>::quiet_NaN()
        : _mm_cvtss_f32(_mm256_castps256_ps128(peak)) / 127.0f;
    const auto divisor = _mm256_blendv_ps(peak, _mm256_set1_ps(1.0f),
                                           _mm256_cmp_ps(peak, _mm256_setzero_ps(), _CMP_EQ_OQ));
    const auto ab = _mm256_packs_epi32(quantize8(a, divisor), quantize8(b, divisor));
    const auto cd = _mm256_packs_epi32(quantize8(c, divisor), quantize8(d, divisor));
    // Both packs are lane-local. Restore consecutive groups of four bytes.
    const auto q = _mm256_permutevar8x32_epi32(_mm256_packs_epi16(ab, cd),
                                                 _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out.qs), q);
}

MX_INLINE __m256 dot(__m256i w, __m256i q, __m256 scale, __m256 sum) noexcept {
    // |w| is unsigned. Move the weight sign onto q, which lies in [-127,127].
    // Each of the eight exact int32 partials is bounded by 4 * 12 * 127.
    const auto u = _mm256_abs_epi8(w);
    const auto s = _mm256_sign_epi8(q, w);
#if defined(MXFP4_VNNI_SHORT_NAME)
    const auto dots = _mm256_dpbusd_epi32(_mm256_setzero_si256(), u, s);
#else
    const auto dots = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), u, s);
#endif
    return _mm256_fmadd_ps(_mm256_cvtepi32_ps(dots), scale, sum);
}

struct VnniOps {
    using Input = Q8Block;
    static constexpr std::size_t step = 1;

    static simd::Tokens<Q8Block> prepare(InputView x, std::size_t M, std::size_t K,
                                          Q8Block* q) noexcept {
        const auto count = K / block_size;
        for (std::size_t m = 0; m < M; ++m)
            for (std::size_t k = 0; k < count; ++k)
                quantize(x.values.data() + m * x.stride + k * block_size, q[m * count + k]);
        return {q, count};
    }

    template<int Rows, int M>
    static MX_INLINE void accumulate(__m256 (&sum)[Rows][M], simd::Tokens<Q8Block> x,
                                     const BlockMXFP4* a, const BlockMXFP4* b) noexcept {
        const auto wa = simd::unpack(*a);
        const auto sa = simd::scale(*a);
        __m256i wb{};
        __m256 sb{};
        if constexpr (Rows == 2) {
            wb = simd::unpack(*b);
            sb = simd::scale(*b);
        }
        simd::unroll<M>([&](auto m) {
            const auto& block = x.data[m * x.stride];
            const auto q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(block.qs));
            const auto sx = _mm256_set1_ps(block.scale);
            sum[0][m] = dot(wa, q, _mm256_mul_ps(sa, sx), sum[0][m]);
            if constexpr (Rows == 2)
                sum[1][m] = dot(wb, q, _mm256_mul_ps(sb, sx), sum[1][m]);
        });
    }
};
} // namespace

const Kernels vnni{simd::gemv<VnniOps>, simd::forward<VnniOps>};
} // namespace mxfp4::detail
