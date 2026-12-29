// SPDX-License-Identifier: MIT
#pragma once
#include "internal.hpp"

#include <immintrin.h>
#include <type_traits>
#include <utility>

#if defined(_MSC_VER)
#define MX_INLINE __forceinline
#else
#define MX_INLINE inline __attribute__((always_inline))
#endif

namespace mxfp4::detail::simd {

// Each 128-bit lane gets a copy of the same table for VPSHUFB.
MX_INLINE __m256i unpack(const BlockMXFP4& block) noexcept {
    const auto table = _mm256_broadcastsi128_si256(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(e2m1_x2)));
    const auto bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(block.qs));
    const auto halves = _mm256_inserti128_si256(_mm256_castsi128_si256(bytes),
                                                _mm_srli_epi16(bytes, 4), 1);
    return _mm256_shuffle_epi8(table, _mm256_and_si256(halves, _mm256_set1_epi8(15)));
}

MX_INLINE __m256 scale(const BlockMXFP4& block) noexcept {
    return _mm256_set1_ps(0.5f * e8m0_scale(block.e8m0));
}

MX_INLINE float reduce(__m256 v) noexcept {
    const auto a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    const auto b = _mm_add_ps(a, _mm_movehl_ps(a, a));
    return _mm_cvtss_f32(_mm_add_ss(b, _mm_shuffle_ps(b, b, 0x55)));
}

// exp(-|x|) = 2^n * exp(r), |r| <= ln(2)/2. Use a degree-six Taylor
// polynomial and split ln(2) so the reduced argument retains its precision.
MX_INLINE __m256 swiglu(__m256 gate, __m256 up) noexcept {
    const auto one = _mm256_set1_ps(1.0f);
    const auto neg = _mm256_or_ps(gate, _mm256_set1_ps(-0.0f));
    const auto z = _mm256_max_ps(_mm256_set1_ps(-87.0f), neg);
    const auto n = _mm256_round_ps(_mm256_mul_ps(z, _mm256_set1_ps(1.44269504089f)),
                                    _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    auto r = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693145751953125f), z);
    r = _mm256_fnmadd_ps(n, _mm256_set1_ps(1.42860676533e-6f), r);
    auto p = _mm256_set1_ps(1.0f / 720.0f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 120.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 24.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 6.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5f));
    p = _mm256_fmadd_ps(p, r, one);
    p = _mm256_fmadd_ps(p, r, one);
    const auto power = _mm256_slli_epi32(
        _mm256_add_epi32(_mm256_cvttps_epi32(n), _mm256_set1_epi32(127)), 23);
    const auto exp = _mm256_and_ps(_mm256_cmp_ps(neg, _mm256_set1_ps(-87.0f), _CMP_GE_OQ),
                                    _mm256_mul_ps(p, _mm256_castsi256_ps(power)));
    const auto numerator = _mm256_blendv_ps(one, exp, gate);
    const auto sigmoid = _mm256_div_ps(numerator, _mm256_add_ps(one, exp));
    return _mm256_mul_ps(_mm256_mul_ps(gate, sigmoid), up);
}

template<class F, int... J>
MX_INLINE void unroll_impl(F f, std::integer_sequence<int, J...>) noexcept {
    (f(std::integral_constant<int, J>{}), ...);
}

template<int N, class F>
MX_INLINE void unroll(F f) noexcept {
    unroll_impl(f, std::make_integer_sequence<int, N>{});
}

template<class T>
struct Tokens {
    const T* data;
    std::size_t stride;
};

// A tile computes either two projection rows or a gate/up pair. For larger
// batches, finish a group before starting the next to bound live YMM registers.
template<class Ops, int M, int Rows>
MX_INLINE void tile(Tokens<typename Ops::Input> x, const BlockMXFP4* a,
                    const BlockMXFP4* b, std::size_t count,
                    float* y0, float* y1, std::size_t stride) noexcept {
    if constexpr (M > 5) {
        constexpr int first = (M + 1) / 2;
        tile<Ops, first, Rows>(x, a, b, count, y0, y1, stride);
        tile<Ops, M - first, Rows>({x.data + first * x.stride, x.stride}, a, b, count,
                                 y0 + first * stride, Rows == 2 ? y1 + first * stride : nullptr,
                                 stride);
    } else {
        __m256 sums[Rows][M]{};
        for (std::size_t k = 0; k < count; ++k) {
            Ops::accumulate(sums, x, a, b);
            x.data += Ops::step;
            ++a;
            if constexpr (Rows == 2) ++b;
        }
        unroll<M>([&](auto m) {
            y0[m * stride] = reduce(sums[0][m]);
            if constexpr (Rows == 2) y1[m * stride] = reduce(sums[1][m]);
        });
    }
}

template<class Ops, int M>
void project(MatrixView w, Tokens<typename Ops::Input> x, OutputView y) noexcept {
    const auto count = w.cols / block_size;
    std::size_t r = 0;
    for (; r + 1 < w.rows; r += 2) {
        const auto* a = w.blocks.data() + r * w.stride_blocks;
        tile<Ops, M, 2>(x, a, a + w.stride_blocks, count, y.values.data() + r,
                        y.values.data() + r + 1, y.stride);
    }
    if (r < w.rows) {
        tile<Ops, M, 1>(x, w.blocks.data() + r * w.stride_blocks, nullptr, count,
                        y.values.data() + r, nullptr, y.stride);
    }
}

template<class Ops, int M>
void gated(const Mxfp4ExpertView& e, Tokens<typename Ops::Input> x,
           float* hidden) noexcept {
    // Both input widths are multiples of 32. All activations fit full vectors.
    for (std::size_t r = 0; r < e.I; r += 8) {
        alignas(32) float gate[M * 8], up[M * 8];
        for (std::size_t j = 0; j < 8; ++j) {
            const auto* a = e.gate.blocks.data() + (r + j) * e.gate.stride_blocks;
            const auto* b = e.up.blocks.data() + (r + j) * e.up.stride_blocks;
            tile<Ops, M, 2>(x, a, b, e.H / block_size, gate + j, up + j, 8);
        }
        for (int m = 0; m < M; ++m) {
            const auto v = swiglu(_mm256_load_ps(gate + 8 * m), _mm256_load_ps(up + 8 * m));
            _mm256_storeu_ps(hidden + m * e.I + r, v);
        }
    }
}

template<class F>
void dispatch(std::size_t M, F f) noexcept {
    switch (M) {
    case 1: f.template operator()<1>(); break;
    case 2: f.template operator()<2>(); break;
    case 3: f.template operator()<3>(); break;
    case 4: f.template operator()<4>(); break;
    case 5: f.template operator()<5>(); break;
    case 6: f.template operator()<6>(); break;
    case 7: f.template operator()<7>(); break;
    case 8: f.template operator()<8>(); break;
    }
}

template<class Ops>
void gemv(MatrixView w, std::size_t M, InputView x, OutputView y, Q8Block* q) noexcept {
    const auto inputs = Ops::prepare(x, M, w.cols, q);
    dispatch(M, [&]<int N>() { project<Ops, N>(w, inputs, y); });
}

template<class Ops>
void forward(const Mxfp4ExpertView& e, std::size_t M, InputView x, OutputView y,
             float* hidden, Q8Block* q) noexcept {
    const auto inputs = Ops::prepare(x, M, e.H, q);
    dispatch(M, [&]<int N>() { gated<Ops, N>(e, inputs, hidden); });
    gemv<Ops>(e.down, M, {{hidden, M * e.I}, e.I}, y, q);
}

} // namespace mxfp4::detail::simd
