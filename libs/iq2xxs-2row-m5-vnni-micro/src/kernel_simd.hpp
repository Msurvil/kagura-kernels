#pragma once

#include "internal.hpp"
#include <iq2xxs/tables.hpp>
#include <immintrin.h>

#if defined(_MSC_VER)
#define IQ_INLINE __forceinline
#define IQ_NOINLINE __declspec(noinline)
#else
#define IQ_INLINE inline __attribute__((always_inline))
#define IQ_NOINLINE __attribute__((noinline))
#endif

namespace iq2xxs::detail {
namespace {
IQ_INLINE std::int64_t sign_word(unsigned index) noexcept {
    return std::bit_cast<std::int64_t>(sign_vectors.lanes[index & 127]);
}

struct Group32 {
    __m256i mag;
    __m256i sign;
#if IQ2XXS_USE_VNNI
    __m256 ls_scale;
#else
    __m256i twice_ls;
#endif
};

IQ_INLINE Group32 unpack(const std::uint16_t* p) noexcept {
    const auto* ids = reinterpret_cast<const unsigned char*>(p);
    const auto meta = word(p + 2);
    const __m256i mag = _mm256_set_epi64x(grid[ids[3]], grid[ids[2]],
                                          grid[ids[1]], grid[ids[0]]);
    const __m256i sign = _mm256_set_epi64x(sign_word(meta >> 21), sign_word(meta >> 14),
                                           sign_word(meta >> 7), sign_word(meta));
#if IQ2XXS_USE_VNNI
    const float ls_scale = 0.5f + static_cast<float>(meta >> 28);
    return {mag, sign, _mm256_set1_ps(ls_scale)};
#else
    // Fuse 2*ls_scale = 1 + 2*(meta >> 28) into PMADDWD. The matching
    // factor of 1/2 is folded into the block scale.
    return {mag, sign, _mm256_set1_epi16(static_cast<short>((meta >> 27) | 1u))};
#endif
}

IQ_INLINE __m256 dot32(const Group32& w, const std::int8_t* x) noexcept {
    const auto q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x));
    const auto signed_q = _mm256_sign_epi8(q, w.sign);
#if IQ2XXS_USE_VNNI
    const auto dot = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), w.mag, signed_q);
#else
    // Maximum absolute pair sum = 2*43*127, safely below saturation.
    const auto pairs = _mm256_maddubs_epi16(w.mag, signed_q);
    const auto dot = _mm256_madd_epi16(pairs, w.twice_ls);
#endif
    return _mm256_cvtepi32_ps(dot);
}

IQ_INLINE float horizontal_sum(__m256 v) noexcept {
    __m128 sum = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    sum = _mm_add_ps(sum, _mm_movehl_ps(sum, sum));
    return _mm_cvtss_f32(_mm_add_ss(sum, _mm_shuffle_ps(sum, sum, 0x55)));
}

template<size_t T>
IQ_INLINE void update(__m256 (&acc)[T], const Group32& w, const BlockQ8K* q,
                      size_t blocks, size_t offset, const float* scales) noexcept {
    // T is a compile-time token count. Each dot reuses the same decoded row.
    const auto add = [&](size_t t) {
        const auto& x = q[t * blocks];
#if IQ2XXS_USE_VNNI
        const auto scale = _mm256_mul_ps(_mm256_set1_ps(scales[t]), w.ls_scale);
#else
        const auto scale = _mm256_set1_ps(scales[t]);
#endif
        auto next = _mm256_fmadd_ps(dot32(w, x.qs + offset), scale, acc[t]);
#if defined(__GNUC__)
        // A compiler-only dependency bounds scheduling across tokens. Otherwise
        // some compilers hoist all five activation vectors and spill dot sums.
        if constexpr (T == 5) __asm__ volatile ("" : "+x"(next));
#endif
        acc[t] = next;
    };
    add(0);
    if constexpr (T >= 2) add(1);
    if constexpr (T >= 3) add(2);
    if constexpr (T >= 4) add(3);
    if constexpr (T == 5) add(4);
}

// The T=5, Pair=true instantiation is the dedicated 2x5 kernel. Consume
// one row's sign/magnitude vectors before decoding the next to fit VEX YMMs.
template<size_t T, bool Pair>
IQ_NOINLINE void dot_tile(const BlockIQ2XXS* w0, const BlockIQ2XXS* w1,
                          const BlockQ8K* q, size_t blocks,
                          float* out0, float* out1) noexcept {
    __m256 acc0[T]{}, acc1[T]{};
    for (size_t b = 0; b < blocks; ++b) {
        // AVX2 already applied a factor of two in the integer multiply.
        constexpr float factor = IQ2XXS_USE_VNNI ? 0.25f : 0.125f;
        const float d0 = fp16(w0[b].d) * factor;
        const float d1 = Pair ? fp16(w1[b].d) * factor : 0.0f;
        float scales0[T], scales1[T];
        for (size_t t = 0; t < T; ++t) {
            const float dx = q[t * blocks + b].d;
            scales0[t] = d0 * dx;
            if constexpr (Pair) scales1[t] = d1 * dx;
        }
        for (size_t s = 0; s < 8; ++s) {
            update(acc0, unpack(w0[b].qs + 4 * s), q + b, blocks, s * 32, scales0);
            if constexpr (Pair) {
                update(acc1, unpack(w1[b].qs + 4 * s), q + b, blocks, s * 32, scales1);
            }
        }
    }
    const auto finish = [&](size_t t) {
        out0[t] = horizontal_sum(acc0[t]);
        if constexpr (Pair) out1[t] = horizontal_sum(acc1[t]);
    };
    finish(0);
    if constexpr (T >= 2) finish(1);
    if constexpr (T >= 3) finish(2);
    if constexpr (T >= 4) finish(3);
    if constexpr (T == 5) finish(4);
}

template<size_t T>
void rows(const Matrix& a, size_t token) noexcept {
    const auto* q = a.qx + token * a.blocks;
    auto* out = a.out + token * a.stride;
    const bool paired = a.tile == Tile::two_rows;
    for (size_t n = 0; n < a.rows;) {
        const auto* first = a.w + n * a.blocks;
        const bool adjacent = !a.up && paired && n + 1 < a.rows;
        const auto* second = a.up ? a.up + n * a.blocks : first + a.blocks;
        float v0[T], v1[T];
        if (paired && (a.up || adjacent)) {
            dot_tile<T, true>(first, second, q, a.blocks, v0, v1);
        } else {
            dot_tile<T, false>(first, nullptr, q, a.blocks, v0, nullptr);
            if (a.up) dot_tile<T, false>(second, nullptr, q, a.blocks, v1, nullptr);
        }
        for (size_t t = 0; t < T; ++t) {
            out[t * a.stride + n] = a.up ? swiglu(v0[t], v1[t]) : v0[t];
            if (adjacent) out[t * a.stride + n + 1] = v1[t];
        }
        n += adjacent ? 2 : 1;
    }
}

void multiply_simd(const Matrix& a) noexcept {
    // At most ten live accumulators. Split larger batches into two tiles.
    switch (a.tokens) {
        case 1: rows<1>(a, 0); break;
        case 2: rows<2>(a, 0); break;
        case 3: rows<3>(a, 0); break;
        case 4: rows<4>(a, 0); break;
        case 5: rows<5>(a, 0); break;
        case 6: rows<3>(a, 0); rows<3>(a, 3); break;
        case 7: rows<4>(a, 0); rows<3>(a, 4); break;
        case 8: rows<4>(a, 0); rows<4>(a, 4); break;
    }
}
} // namespace

#if IQ2XXS_USE_VNNI
const Kernels vnni{quantize_avx2, multiply_simd};
#else
const Kernels avx2{quantize_avx2, multiply_simd};
#endif
} // namespace iq2xxs::detail

#undef IQ_INLINE
#undef IQ_NOINLINE
