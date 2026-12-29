// SPDX-License-Identifier: MIT
// Included separately in each ISA translation unit after defining dot().
#pragma once
#include "internal.hpp"
#include <immintrin.h>
#include <utility>

namespace iq1s::detail {
namespace {
#ifdef _MSC_VER
#define IQ_INLINE __forceinline
#else
#define IQ_INLINE inline __attribute__((always_inline))
#endif

IQ_INLINE __m256i load(const void* p) noexcept {
    return _mm256_loadu_si256(static_cast<const __m256i*>(p));
}

// Repeat each header four times. The short multiplies shift its four
// 3-bit fields to bit 13, then a common right shift places them at bit 8.
struct Indices {
    alignas(32) std::uint16_t code[32];

    IQ_INLINE explicit Indices(const BlockIQ1S& w) noexcept {
        const auto h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w.qh));
        const auto dup = _mm256_setr_epi8(0,1,0,1,0,1,0,1,2,3,2,3,2,3,2,3,
                                          4,5,4,5,4,5,4,5,6,7,6,7,6,7,6,7);
        const auto shift = _mm256_setr_epi16(8192,1024,128,16,8192,1024,128,16,
                                              8192,1024,128,16,8192,1024,128,16);
        for (int i = 0; i < 2; ++i) {
            const auto d = _mm256_broadcastsi128_si256(i ? _mm_srli_si128(h,8) : h);
            const auto u = _mm256_shuffle_epi8(d,dup);
            const auto bits = _mm256_srli_epi16(_mm256_mullo_epi16(u,shift),5);
            const auto lo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w.qs+16*i));
            const auto idx = _mm256_or_si256(_mm256_cvtepu8_epi16(lo),
                                               _mm256_and_si256(bits,_mm256_set1_epi16(0x700)));
            _mm256_store_si256(reinterpret_cast<__m256i*>(code + 16*i),idx);
        }
    }
};

// Four 8-value grid entries become 32 unsigned bytes in [0, 2*scale].
IQ_INLINE __m256i decode(const BlockIQ1S& w, const Indices& index, int s) noexcept {
    const int h = w.qh[s];
    const auto* q = index.code + 4*s;
    const auto codes = _mm_setr_epi32(pairs[q[0]], pairs[q[1]], pairs[q[2]], pairs[q[3]]);
    const auto p = _mm256_cvtepu8_epi16(codes);
    const auto unpacked = _mm256_and_si256(_mm256_or_si256(p, _mm256_slli_epi16(p, 4)),
                                            _mm256_set1_epi16(0x0303));
    const auto scale = _mm256_set1_epi16(static_cast<short>(1 | ((h >> 11) & 14)));
    return _mm256_mullo_epi16(unpacked, scale);
}

// In eighths, (v + 1)*8 + (-8 +/- 1) recovers the signed weight and delta.
// Duplicate each sub-block factor for the two adjacent 16-element sums.
IQ_INLINE __m256i factors(const BlockIQ1S& w) noexcept {
    const auto h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w.qh));
    const auto signs = _mm_srai_epi16(h, 15);
    const auto bias = _mm_sub_epi16(_mm_add_epi16(signs, signs), _mm_set1_epi16(7));
    const auto odd = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(h, 11), _mm_set1_epi16(14)),
                                  _mm_set1_epi16(1));
    const auto f = _mm_mullo_epi16(odd, bias);
    return _mm256_set_m128i(_mm_unpackhi_epi16(f,f), _mm_unpacklo_epi16(f,f));
}
IQ_INLINE __m256i correct(__m256i sum, __m256i factor, __m256i bsums) noexcept {
    return _mm256_add_epi32(_mm256_slli_epi32(sum, 3), _mm256_madd_epi16(factor, bsums));
}
IQ_INLINE __m128i reduce4(__m256i a, __m256i b, __m256i c, __m256i d) noexcept {
    const auto h = _mm256_hadd_epi32(_mm256_hadd_epi32(a,b), _mm256_hadd_epi32(c,d));
    return _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1));
}
IQ_INLINE int reduce(__m256i v) noexcept {
    auto h = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    h = _mm_add_epi32(h, _mm_srli_si128(h, 8));
    return _mm_cvtsi128_si32(_mm_add_epi32(h, _mm_srli_si128(h, 4)));
}

template<int M>
struct Acc {
    __m256i v[M];
};

template<bool Two, int M>
IQ_INLINE void update(Acc<M>& a, Acc<M>& b, int t, __m256i wa, __m256i wb,
                      const Q8_K* x, std::size_t n, int s) noexcept {
    // Keep the shared load live in a register. GCC otherwise folds it twice
    // into memory operands under pressure. These constraints emit no code.
    auto activation = load(x[static_cast<std::size_t>(t)*n].qs + 32*s);
#if !defined(_MSC_VER)
    if constexpr (Two) __asm__ volatile("" : "+x"(activation) : "x"(wa), "x"(wb));
#endif
    a.v[t] = dot(a.v[t], wa, activation);
    if constexpr (Two) b.v[t] = dot(b.v[t], wb, activation);
#if !defined(_MSC_VER)
    if constexpr (Two) __asm__ volatile("" :: "x"(a.v[t]), "x"(b.v[t]));
#endif
}

template<bool Two, int M, int... T>
IQ_INLINE void step(Acc<M>& a, Acc<M>& b, __m256i wa, __m256i wb,
                    const Q8_K* x, std::size_t n, int s, std::integer_sequence<int,T...>) noexcept {
    if constexpr (M == 5 && Two) {
        // Five shared loads feeding ten independent YMM dependency chains.
        update<true>(a,b,0,wa,wb,x,n,s);
        update<true>(a,b,1,wa,wb,x,n,s);
        update<true>(a,b,2,wa,wb,x,n,s);
        update<true>(a,b,3,wa,wb,x,n,s);
        update<true>(a,b,4,wa,wb,x,n,s);
    } else {
        (update<Two>(a,b,T,wa,wb,x,n,s), ...);
    }
}

template<bool Two, int M>
IQ_INLINE void apply(Acc<M>& a, Acc<M>& b, std::size_t t, __m256i fa, __m256i fb,
                     const Q8_K* x, std::size_t n) noexcept {
    auto sums = load(x[t*n].bsums);
#if !defined(_MSC_VER)
    if constexpr (Two) __asm__ volatile("" : "+x"(sums) : "x"(fa), "x"(fb));
#endif
    a.v[t] = correct(a.v[t],fa,sums);
    if constexpr (Two) b.v[t] = correct(b.v[t],fb,sums);
}

template<bool Two, int M, int... T>
IQ_INLINE void corrections(Acc<M>& a, Acc<M>& b, const BlockIQ1S& wa, const BlockIQ1S* wb,
                           const Q8_K* x, std::size_t n, std::integer_sequence<int,T...>) noexcept {
    const auto fa = factors(wa);
    const auto fb = Two ? factors(*wb) : _mm256_setzero_si256();
    (apply<Two>(a,b,T,fa,fb,x,n), ...);
}

template<int M, int... T>
IQ_INLINE void finish(const Acc<M>& a, const BlockIQ1S& w, const Q8_K* x, std::size_t n,
                      float* y, std::integer_sequence<int,T...>) noexcept {
    const float d = fp16_to_float(w.d) * 0.125f;
    // Only complete, corrected integer dot products cross into floating point.
    if constexpr (M >= 4) {
        const auto sum = reduce4(a.v[0], a.v[1], a.v[2], a.v[3]);
        const auto dx = _mm_setr_ps(x[0].d, x[n].d, x[2*n].d, x[3*n].d);
        const auto scaled = _mm_mul_ps(_mm_cvtepi32_ps(sum), _mm_mul_ps(_mm_set1_ps(d), dx));
        _mm_storeu_ps(y, _mm_add_ps(_mm_loadu_ps(y), scaled));
    }
    if constexpr (M == 8) {
        const auto sum = reduce4(a.v[4], a.v[5], a.v[6], a.v[7]);
        const auto dx = _mm_setr_ps(x[4*n].d, x[5*n].d, x[6*n].d, x[7*n].d);
        const auto scaled = _mm_mul_ps(_mm_cvtepi32_ps(sum), _mm_mul_ps(_mm_set1_ps(d), dx));
        _mm_storeu_ps(y+4, _mm_add_ps(_mm_loadu_ps(y+4), scaled));
    }
    if constexpr (M % 4 != 0) {
        const auto store = [&](std::size_t t) {
            if (t >= M - M%4) y[t] += static_cast<float>(reduce(a.v[t])) * (d * x[t*n].d);
        };
        (store(T), ...);
    }
}

struct Decoded { __m256i a[8], b[8]; };

template<int M, int... S>
IQ_INLINE void cached_steps(Acc<M>& a, Acc<M>& b, const Decoded& cache, const Q8_K* x,
                            std::size_t n, std::integer_sequence<int,S...>) noexcept {
    constexpr auto indices = std::make_integer_sequence<int,M>{};
    (step<true>(a,b,cache.a[S],cache.b[S],x,n,S,indices), ...);
}

template<int M, bool Two, bool Cached = false>
IQ_INLINE void tile(const BlockIQ1S& wa, const BlockIQ1S* wb, const Q8_K* x, std::size_t n,
                    float* ya, float* yb, const Decoded* cache = nullptr) noexcept {
    Acc<M> a{}, b{};
    constexpr auto indices = std::make_integer_sequence<int,M>{};
    if constexpr (Cached) {
        cached_steps(a,b,*cache,x,n,std::make_integer_sequence<int,8>{});
    } else {
        const Indices ia(wa), ib(Two ? *wb : wa);
        for (int s = 0; s < 8; ++s) {
            const auto u = decode(wa,ia,s);
            auto v = _mm256_setzero_si256();
            if constexpr (Two) v = decode(*wb,ib,s);
            step<Two>(a,b,u,v,x,n,s,indices);
        }
    }
    corrections<Two>(a,b,wa,wb,x,n,indices);
    finish(a, wa, x, n, ya, indices);
    if constexpr (Two) finish(b, *wb, x, n, yb, indices);
}

template<int M, bool Two>
void kernel(const BlockIQ1S* a, const BlockIQ1S* b, const Q8_K* x, std::size_t n,
            float* ya, float* yb) noexcept {
    for (int t = 0; t < M; ++t) {
        ya[t] = 0;
        if constexpr (Two) yb[t] = 0;
    }
    for (std::size_t k = 0; k < n; ++k) {
        if constexpr (Two && M >= 5) {
            // Stage the two blocks once. Five tokens fit in a single register
            // tile. Six to eight use disjoint tiles within the 16 VEX registers.
            Decoded cache;
            const Indices ia(a[k]), ib(b[k]);
            for (int s = 0; s < 8; ++s) {
                cache.a[s] = decode(a[k],ia,s);
                cache.b[s] = decode(b[k],ib,s);
            }
            if constexpr (M == 5) tile<5,true,true>(a[k], b+k, x+k, n, ya, yb, &cache);
            else {
                tile<4,true,true>(a[k], b+k, x+k, n, ya, yb, &cache);
                tile<M-4,true,true>(a[k], b+k, x+k+4*n, n, ya+4, yb+4, &cache);
            }
        } else {
            tile<M,Two>(a[k], Two ? b+k : nullptr, x+k, n, ya, yb);
        }
    }
}
Kernels simd_kernels(std::size_t m) noexcept {
    return specialize(m, []<int M> { return Kernels{kernel<M,false>, kernel<M,true>}; });
}
#undef IQ_INLINE
} // namespace
} // namespace iq1s::detail
