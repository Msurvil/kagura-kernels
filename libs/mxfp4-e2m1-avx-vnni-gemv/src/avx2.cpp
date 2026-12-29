// SPDX-License-Identifier: MIT
#include "simd.hpp"

namespace mxfp4::detail {
namespace {
struct FloatOps {
    using Input = float;
    static constexpr auto step = block_size;

    static simd::Tokens<float> prepare(InputView x, std::size_t, std::size_t, Q8Block*) noexcept {
        return {x.values.data(), x.stride};
    }

    template<int J>
    static MX_INLINE __m256 weights(__m256i packed, __m256 scale) noexcept {
        auto lane = _mm256_extracti128_si256(packed, J / 2);
        if constexpr (J % 2) lane = _mm_srli_si128(lane, 8);
        return _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lane)), scale);
    }

    template<int Rows, int M>
    static MX_INLINE void accumulate(__m256 (&sum)[Rows][M], simd::Tokens<float> x,
                                     const BlockMXFP4* a, const BlockMXFP4* b) noexcept {
        const auto wa = simd::unpack(*a);
        const auto sa = simd::scale(*a);
        __m256i wb{};
        __m256 sb{};
        if constexpr (Rows == 2) {
            wb = simd::unpack(*b);
            sb = simd::scale(*b);
        }
        simd::unroll<4>([&](auto j) {
            const auto v0 = weights<decltype(j)::value>(wa, sa);
            __m256 v1{};
            if constexpr (Rows == 2) v1 = weights<decltype(j)::value>(wb, sb);
            simd::unroll<M>([&](auto m) {
                const auto input = _mm256_loadu_ps(x.data + m * x.stride + j * 8);
                sum[0][m] = _mm256_fmadd_ps(v0, input, sum[0][m]);
                if constexpr (Rows == 2) sum[1][m] = _mm256_fmadd_ps(v1, input, sum[1][m]);
            });
        });
    }
};
} // namespace

const Kernels avx2{simd::gemv<FloatOps>, simd::forward<FloatOps>};
} // namespace mxfp4::detail
