// SPDX-License-Identifier: MIT
#include "kernels.hpp"

#include <immintrin.h>

namespace simd_rmsnorm_rope::detail {
namespace {

struct Avx2 {
    using Vec = __m256;
    static constexpr std::size_t width = 8;

    static Vec load(const float* p) noexcept { return _mm256_loadu_ps(p); }
    static Vec load(const fp16* p) noexcept {
        return _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)));
    }
    static Vec load(const bf16* p) noexcept {
        const auto bits = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
        return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(bits), 16));
    }

    static void store(float* p, Vec x) noexcept { _mm256_storeu_ps(p, x); }
    static void store(fp16* p, Vec x) noexcept {
        const auto bits = _mm256_cvtps_ph(x, _MM_FROUND_TO_NEAREST_INT);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(p), bits);
    }
    static void store(bf16* p, Vec x) noexcept {
        const auto bits = _mm256_castps_si256(x);
        const auto high = _mm256_srli_epi32(bits, 16);
        const auto odd = _mm256_and_si256(high, _mm256_set1_epi32(1));
        const auto bias = _mm256_add_epi32(_mm256_set1_epi32(0x7fff), odd);
        const auto rounded = _mm256_srli_epi32(_mm256_add_epi32(bits, bias), 16);
        const auto quiet = _mm256_or_si256(high, _mm256_set1_epi32(0x40));
        const auto nan = _mm256_castps_si256(_mm256_cmp_ps(x, x, _CMP_UNORD_Q));
        const auto result = _mm256_blendv_epi8(rounded, quiet, nan);
        const auto packed = _mm_packus_epi32(_mm256_castsi256_si128(result),
                                             _mm256_extracti128_si256(result, 1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(p), packed);
    }

    static Vec splat(float x) noexcept { return _mm256_set1_ps(x); }
    static Vec add(Vec a, Vec b) noexcept { return _mm256_add_ps(a, b); }
    static Vec mul(Vec a, Vec b) noexcept { return _mm256_mul_ps(a, b); }
    static Vec square_add(Vec x, Vec acc) noexcept { return _mm256_fmadd_ps(x, x, acc); }
    static float horizontal_sum(Vec x) noexcept {
        auto sum = _mm_add_ps(_mm256_castps256_ps128(x), _mm256_extractf128_ps(x, 1));
        sum = _mm_add_ps(sum, _mm_movehl_ps(sum, sum));
        return _mm_cvtss_f32(_mm_add_ss(sum, _mm_shuffle_ps(sum, sum, 0x55)));
    }

    template<Layout layout>
    static void rotate(Vec& a, Vec& b, const float* cos, const float* sin) noexcept {
        auto c = load(cos);
        auto s = load(sin);
        if constexpr (layout == Layout::NeoX) {
            const auto real = _mm256_fmsub_ps(a, c, mul(b, s));
            b = _mm256_fmadd_ps(b, c, mul(a, s));
            a = real;
        } else {
            // Group coefficient pairs by 128-bit lane, then duplicate each
            // coefficient for the adjacent real and imaginary components.
            c = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(c), 0xd8));
            s = _mm256_castpd_ps(_mm256_permute4x64_pd(_mm256_castps_pd(s), 0xd8));
            a = _mm256_fmaddsub_ps(a, _mm256_unpacklo_ps(c, c),
                                   mul(_mm256_permute_ps(a, 0xb1), _mm256_unpacklo_ps(s, s)));
            b = _mm256_fmaddsub_ps(b, _mm256_unpackhi_ps(c, c),
                                   mul(_mm256_permute_ps(b, 0xb1), _mm256_unpackhi_ps(s, s)));
        }
    }
};

} // namespace

template<Element T>
const Kernels<T>& avx2_kernels() noexcept {
    static constexpr Kernels<T> kernels{norm_kernel<Avx2, T>, rope_kernel<Avx2, T>};
    return kernels;
}

template const Kernels<float>& avx2_kernels<float>() noexcept;
template const Kernels<fp16>& avx2_kernels<fp16>() noexcept;
template const Kernels<bf16>& avx2_kernels<bf16>() noexcept;

} // namespace simd_rmsnorm_rope::detail
