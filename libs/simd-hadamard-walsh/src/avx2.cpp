// SPDX-License-Identifier: MIT
#include "kernels.hpp"

#include <immintrin.h>
#include <utility>

#if defined(_MSC_VER)
#define SHW_INLINE __forceinline
#else
#define SHW_INLINE inline __attribute__((always_inline))
#endif

namespace shw::detail {
namespace {

// In each pair (a,b), swap the lanes and add (+a,-b). Multiplication
// by +/-1 is exact, so FMA rounds just once as in scalar add/sub.
SHW_INLINE __m256 butterfly8(__m256 x) noexcept {
    const auto s1 = _mm256_setr_ps(1,-1,1,-1,1,-1,1,-1);
    const auto s2 = _mm256_setr_ps(1,1,-1,-1,1,1,-1,-1);
    const auto s4 = _mm256_setr_ps(1,1,1,1,-1,-1,-1,-1);
    x = _mm256_fmadd_ps(x, s1, _mm256_permute_ps(x, 0xb1));
    x = _mm256_fmadd_ps(x, s2, _mm256_permute_ps(x, 0x4e));
    return _mm256_fmadd_ps(x, s4, _mm256_permute2f128_ps(x, x, 0x01));
}

SHW_INLINE __m256 flip(__m256 x, std::uint8_t bits) noexcept {
    const auto shifts = _mm256_setr_epi32(31,30,29,28,27,26,25,24);
    const auto mask = _mm256_sllv_epi32(_mm256_set1_epi32(bits), shifts);
    return _mm256_xor_ps(x, _mm256_and_ps(_mm256_castsi256_ps(mask), _mm256_set1_ps(-0.0f)));
}

SHW_INLINE void pair(__m256& a, __m256& b) noexcept {
    const auto sum = _mm256_add_ps(a, b);
    b = _mm256_sub_ps(a, b);
    a = sum;
}

template<std::size_t... I>
SHW_INLINE void join(__m256* x, std::index_sequence<I...>) noexcept {
    (pair(x[I], x[I + sizeof...(I)]), ...);
}

// Unroll depth-first so the smaller subtransforms complete in registers.
template<std::size_t N, bool Rotate>
SHW_INLINE void butterflies(__m256* x, const float* input, const std::uint8_t* signs) noexcept {
    if constexpr (N == 8) {
        auto v = _mm256_loadu_ps(input);
        if constexpr (Rotate) v = flip(v, *signs);
        *x = butterfly8(v);
    } else {
        butterflies<N / 2, Rotate>(x, input, signs);
        butterflies<N / 2, Rotate>(x + N / 16, input + N / 2, Rotate ? signs + N / 16 : nullptr);
        join(x, std::make_index_sequence<N / 16>{});
    }
}

struct Avx2 {
    static constexpr std::size_t width = 8;
    static __m256 broadcast(float x) noexcept { return _mm256_set1_ps(x); }
    static __m256 load(const float* p) noexcept { return _mm256_loadu_ps(p); }
    static __m256 add(__m256 a, __m256 b) noexcept { return _mm256_add_ps(a, b); }
    static __m256 sub(__m256 a, __m256 b) noexcept { return _mm256_sub_ps(a, b); }

    template<bool Final>
    static SHW_INLINE void store(float* p, __m256 x, __m256 scale) noexcept {
        if constexpr (Final) x = _mm256_mul_ps(x, scale);
        _mm256_storeu_ps(p, x);
    }

    template<std::size_t N, bool Rotate, bool Final>
    static SHW_INLINE void block(const float* input, float* output, const std::uint8_t* signs,
                                 float scale) noexcept {
        __m256 x[N / 8];
        const auto multiplier = broadcast(scale);
        if constexpr (N == 128) {
            // Join two 64-point transforms directly into paired output stores.
            // This shortens live ranges when the row spans all 16 YMM registers.
            butterflies<64, Rotate>(x, input, signs);
            butterflies<64, Rotate>(x + 8, input + 64, Rotate ? signs + 8 : nullptr);
            for (std::size_t i = 0; i < 8; ++i) {
                store<Final>(output + 8 * i, add(x[i], x[i + 8]), multiplier);
                store<Final>(output + 8 * i + 64, sub(x[i], x[i + 8]), multiplier);
            }
        } else {
            butterflies<N, Rotate>(x, input, signs);
            for (std::size_t i = 0; i < N / 8; ++i) {
                store<Final>(output + 8 * i, x[i], multiplier);
            }
        }
    }
};

} // namespace

void avx2_rows(const float* input, float* output, const std::uint8_t* signs,
               std::size_t rows, std::size_t n, bool normalize) noexcept {
    if (n < 8) scalar_rows(input, output, signs, rows, n, normalize);
    else if (signs) transform<Avx2, true>(input, output, signs, rows, n, true);
    else transform<Avx2, false>(input, output, nullptr, rows, n, normalize);
}

} // namespace shw::detail
