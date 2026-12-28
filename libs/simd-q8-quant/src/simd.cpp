// SPDX-License-Identifier: MIT
// Compiled once for AVX2 and, where supported, again with AVX-VNNI.
#include "kernels.h"
#include "activation.h"

#include <immintrin.h>

namespace simd_q8::detail {
namespace {

inline __m256 silu(__m256 x) noexcept {
    const auto one = _mm256_set1_ps(1.0f);
    const auto bounded = _mm256_min_ps(x, _mm256_set1_ps(max_gate));
    const auto biased = _mm256_fnmadd_ps(bounded, _mm256_set1_ps(log2e), _mm256_set1_ps(bias));
    const auto scale = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_castps_si256(biased), 23));
    const auto k = _mm256_sub_ps(biased, _mm256_set1_ps(bias));
    const auto r = _mm256_fnmsub_ps(k, _mm256_set1_ps(ln2), bounded);
    const auto r2 = _mm256_mul_ps(r, r);
    const auto high = _mm256_fmadd_ps(r, _mm256_set1_ps(1.0f / 120), _mm256_set1_ps(fourth));
    const auto low = _mm256_fmadd_ps(r, _mm256_set1_ps(1.0f / 6), _mm256_set1_ps(0.5f));
    const auto p = _mm256_fmadd_ps(r2, _mm256_fmadd_ps(r2, high, low), _mm256_add_ps(one, r));
    return _mm256_div_ps(x, _mm256_fmadd_ps(scale, p, one));
}

inline __m256 exceptional(__m256 gate) noexcept {
    return _mm256_cmp_ps(gate, _mm256_set1_ps(min_gate), _CMP_NGE_UQ);
}

void activate(const float* gate, const float* up, float* dst, std::size_t n) noexcept {
    const auto limit = _mm256_set1_ps(std::numeric_limits<float>::max());
    const auto lower = _mm256_set1_ps(-std::numeric_limits<float>::max());
    while (n >= 8) {
        const auto g = _mm256_loadu_ps(gate);
        if (_mm256_movemask_ps(exceptional(g))) [[unlikely]] {
            scalar.activation(gate, up, dst, 8);
        } else {
            auto x = _mm256_mul_ps(silu(g), _mm256_loadu_ps(up));
            x = _mm256_and_ps(x, _mm256_cmp_ps(x, x, _CMP_ORD_Q));
            _mm256_storeu_ps(dst, _mm256_max_ps(lower, _mm256_min_ps(limit, x)));
        }
        gate += 8;
        up += 8;
        dst += 8;
        n -= 8;
    }
    if (n) scalar.activation(gate, up, dst, n);
}

inline __m256i magnitude(__m256 x) noexcept {
    return _mm256_and_si256(_mm256_castps_si256(x), _mm256_set1_epi32(0x7fffffff));
}

inline float absmax(__m256 a, __m256 b, __m256 c, __m256 d) noexcept {
    // Nonnegative bit patterns are ordered as integers, with all NaNs above
    // infinity. This also detects a NaN in any lane without a separate scan.
    const auto ab = _mm256_max_epi32(magnitude(a), magnitude(b));
    const auto cd = _mm256_max_epi32(magnitude(c), magnitude(d));
    const auto all = _mm256_max_epi32(ab, cd);
    auto m = _mm_max_epi32(_mm256_castsi256_si128(all), _mm256_extracti128_si256(all, 1));
    m = _mm_max_epi32(m, _mm_shuffle_epi32(m, 0x4e));
    m = _mm_max_epi32(m, _mm_shuffle_epi32(m, 0xb1));
    return _mm_cvtss_f32(_mm_castsi128_ps(m));
}

inline float signed_sum(__m256i bytes) noexcept {
#ifdef Q8_BUILD_VNNI
    const auto sums = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), _mm256_set1_epi8(1), bytes);
#else
    const auto pairs = _mm256_maddubs_epi16(_mm256_set1_epi8(1), bytes);
    const auto sums = _mm256_madd_epi16(pairs, _mm256_set1_epi16(1));
#endif
    auto s = _mm_add_epi32(_mm256_castsi256_si128(sums), _mm256_extracti128_si256(sums, 1));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4e));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xb1));
    return _mm_cvtss_f32(_mm_cvtepi32_ps(s));
}

template<class B>
inline void pack(__m256 a, __m256 b, __m256 c, __m256 d, float peak, B& dst) noexcept {
    if (!(peak >= small_peak<B> && peak <= input_limit<B>)) {
        if (peak == 0) {
            dst = {};
        } else {
            float x[block_size];
            _mm256_storeu_ps(x, a);
            _mm256_storeu_ps(x + 8, b);
            _mm256_storeu_ps(x + 16, c);
            _mm256_storeu_ps(x + 24, d);
            pack_scalar(x, dst);
        }
        return;
    }
    const float scale = peak / 127.0f;
    const auto inv = _mm256_set1_ps(127.0f / peak);
    const auto qa = _mm256_cvtps_epi32(_mm256_mul_ps(a, inv));
    const auto qb = _mm256_cvtps_epi32(_mm256_mul_ps(b, inv));
    const auto qc = _mm256_cvtps_epi32(_mm256_mul_ps(c, inv));
    const auto qd = _mm256_cvtps_epi32(_mm256_mul_ps(d, inv));
    const auto bytes = _mm256_packs_epi16(_mm256_packs_epi32(qa, qb), _mm256_packs_epi32(qc, qd));
    // Packs interleave the two 128-bit halves. Restore groups of four in order.
    const auto order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst.qs), _mm256_permutevar8x32_epi32(bytes, order));
    const float s = scale * signed_sum(bytes);
    if constexpr (half_header<B>) {
        auto ds = _mm_unpacklo_ps(_mm_set_ss(scale), _mm_set_ss(s));
        ds = _mm_max_ps(_mm_set1_ps(-half_max), _mm_min_ps(ds, _mm_set1_ps(half_max)));
        const auto halves = _mm_cvtps_ph(ds, _MM_FROUND_TO_NEAREST_INT);
        dst.d = static_cast<std::uint16_t>(_mm_extract_epi16(halves, 0));
        dst.s = static_cast<std::uint16_t>(_mm_extract_epi16(halves, 1));
    } else {
        dst.d = scale;
        dst.s = finite_or_zero(s);
    }
}

inline __m256 load(const float* x) noexcept { return _mm256_loadu_ps(x); }

inline __m256 load(const std::uint16_t* x) noexcept {
    const auto words = _mm_loadu_si128(reinterpret_cast<const __m128i*>(x));
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(words), 16));
}

template<class T, class B>
void encode(const T* src, B* dst, std::size_t blocks) noexcept {
    for (std::size_t i = 0; i < blocks; ++i, src += block_size) {
        const auto a = load(src), b = load(src + 8), c = load(src + 16), d = load(src + 24);
        pack(a, b, c, d, absmax(a, b, c, d), dst[i]);
    }
}

struct Products {
    __m256 a, b, c, d;
    float peak;
};

inline Products prepare(const float* gate, const float* up) noexcept {
    const auto g0 = load(gate), g1 = load(gate + 8), g2 = load(gate + 16), g3 = load(gate + 24);
    const auto first = _mm256_or_ps(exceptional(g0), exceptional(g1));
    const auto last = _mm256_or_ps(exceptional(g2), exceptional(g3));
    if (_mm256_movemask_ps(_mm256_or_ps(first, last))) [[unlikely]] {
        float x[block_size];
        scalar.activation(gate, up, x, block_size);
        const auto a = load(x), b = load(x + 8), c = load(x + 16), d = load(x + 24);
        return {a, b, c, d, absmax(a, b, c, d)};
    }
    const auto a = _mm256_mul_ps(silu(g0), load(up));
    const auto b = _mm256_mul_ps(silu(g1), load(up + 8));
    const auto c = _mm256_mul_ps(silu(g2), load(up + 16));
    const auto d = _mm256_mul_ps(silu(g3), load(up + 24));
    return {a, b, c, d, absmax(a, b, c, d)};
}

template<class B>
void fused(const float* gate, const float* up, B* dst, std::size_t blocks) noexcept {
    if (!blocks) return;
    // Pipeline consecutive blocks so the next SiLU and peak reduction
    // overlap packing the current block. Scratch space is independent of n.
    auto current = prepare(gate, up);
    for (std::size_t i = 1; i < blocks; ++i) {
        const auto next = prepare(gate + i * block_size, up + i * block_size);
        pack(current.a, current.b, current.c, current.d, current.peak, dst[i - 1]);
        current = next;
    }
    pack(current.a, current.b, current.c, current.d, current.peak, dst[blocks - 1]);
}

template<class B>
void decode(const B* src, float* dst, std::size_t blocks) noexcept {
    for (std::size_t i = 0; i < blocks; ++i, dst += block_size) {
        __m256 scale;
        if constexpr (half_header<B>)
            scale = _mm256_broadcastss_ps(_mm_cvtph_ps(_mm_cvtsi32_si128(src[i].d)));
        else
            scale = _mm256_set1_ps(src[i].d);
        for (std::size_t j = 0; j < block_size; j += 8) {
            const auto bytes = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(src[i].qs + j));
            const auto x = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(bytes));
            _mm256_storeu_ps(dst + j, _mm256_mul_ps(scale, x));
        }
    }
}

}  // namespace

#ifdef Q8_BUILD_VNNI
constinit const Kernels vnni = {
#else
constinit const Kernels avx2 = {
#endif
    {encode, encode, fused, decode}, {encode, encode, fused, decode}, activate
};
}  // namespace simd_q8::detail
