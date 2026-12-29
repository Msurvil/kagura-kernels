#include "core.hpp"

#include <immintrin.h>

namespace mxfp4::detail {
namespace {

// Positive IEEE encodings sort as integers. Stripping the sign also makes
// any NaN larger than infinity, even if it occurs in the first vector.
inline __m256i max64(__m256i a, __m256i b) noexcept {
    return _mm256_blendv_epi8(b, a, _mm256_cmpgt_epi64(a, b));
}

inline __m256i quantize(__m256 x, __m256 inverse) noexcept {
    const __m256 a = _mm256_mul_ps(_mm256_andnot_ps(_mm256_set1_ps(-0.0f), x), inverse);
    const auto sign = _mm256_slli_epi32(_mm256_srli_epi32(_mm256_castps_si256(x), 31), 3);
    // Each true comparison is -1. Alternate strict and inclusive comparisons
    // so adjacent bins agree on the even endpoint of every tie.
    const auto m0 = _mm256_castps_si256(_mm256_cmp_ps(a, _mm256_set1_ps(midpoints[0]), _CMP_GT_OQ));
    const auto m1 = _mm256_castps_si256(_mm256_cmp_ps(a, _mm256_set1_ps(midpoints[1]), _CMP_GE_OQ));
    const auto m2 = _mm256_castps_si256(_mm256_cmp_ps(a, _mm256_set1_ps(midpoints[2]), _CMP_GT_OQ));
    const auto m3 = _mm256_castps_si256(_mm256_cmp_ps(a, _mm256_set1_ps(midpoints[3]), _CMP_GE_OQ));
    const auto m4 = _mm256_castps_si256(_mm256_cmp_ps(a, _mm256_set1_ps(midpoints[4]), _CMP_GT_OQ));
    const auto m5 = _mm256_castps_si256(_mm256_cmp_ps(a, _mm256_set1_ps(midpoints[5]), _CMP_GE_OQ));
    const auto m6 = _mm256_castps_si256(_mm256_cmp_ps(a, _mm256_set1_ps(midpoints[6]), _CMP_GT_OQ));
    const auto lo = _mm256_add_epi32(_mm256_add_epi32(m0, m1), _mm256_add_epi32(m2, m3));
    const auto hi = _mm256_add_epi32(_mm256_add_epi32(m4, m5), m6);
    return _mm256_sub_epi32(sign, _mm256_add_epi32(lo, hi));
}

inline __m128i quantize(__m256d x, __m256d inverse) noexcept {
    const __m256d a = _mm256_mul_pd(_mm256_andnot_pd(_mm256_set1_pd(-0.0), x), inverse);
    const auto sign = _mm256_slli_epi64(_mm256_srli_epi64(_mm256_castpd_si256(x), 63), 3);
    const auto m0 = _mm256_castpd_si256(_mm256_cmp_pd(a, _mm256_set1_pd(midpoints[0]), _CMP_GT_OQ));
    const auto m1 = _mm256_castpd_si256(_mm256_cmp_pd(a, _mm256_set1_pd(midpoints[1]), _CMP_GE_OQ));
    const auto m2 = _mm256_castpd_si256(_mm256_cmp_pd(a, _mm256_set1_pd(midpoints[2]), _CMP_GT_OQ));
    const auto m3 = _mm256_castpd_si256(_mm256_cmp_pd(a, _mm256_set1_pd(midpoints[3]), _CMP_GE_OQ));
    const auto m4 = _mm256_castpd_si256(_mm256_cmp_pd(a, _mm256_set1_pd(midpoints[4]), _CMP_GT_OQ));
    const auto m5 = _mm256_castpd_si256(_mm256_cmp_pd(a, _mm256_set1_pd(midpoints[5]), _CMP_GE_OQ));
    const auto m6 = _mm256_castpd_si256(_mm256_cmp_pd(a, _mm256_set1_pd(midpoints[6]), _CMP_GT_OQ));
    const auto lo = _mm256_add_epi64(_mm256_add_epi64(m0, m1), _mm256_add_epi64(m2, m3));
    const auto hi = _mm256_add_epi64(_mm256_add_epi64(m4, m5), m6);
    const auto codes = _mm256_sub_epi64(sign, _mm256_add_epi64(lo, hi));
    return _mm256_castsi256_si128(_mm256_permutevar8x32_epi32(
        codes, _mm256_setr_epi32(0, 2, 4, 6, 0, 0, 0, 0)));
}

inline __m256i eight(const float* input, float inverse) noexcept {
    return quantize(_mm256_loadu_ps(input), _mm256_set1_ps(inverse));
}

inline __m256i eight(const double* input, double inverse) noexcept {
    const auto low = quantize(_mm256_loadu_pd(input), _mm256_set1_pd(inverse));
    const auto high = quantize(_mm256_loadu_pd(input + 4), _mm256_set1_pd(inverse));
    return _mm256_inserti128_si256(_mm256_castsi128_si256(low), high, 1);
}

struct Avx2 {
    static double maximum(const float* x) noexcept {
        const auto mask = _mm256_set1_epi32(0x7fffffff);
        auto peak = _mm256_setzero_si256();
        for (int i = 0; i < 32; i += 8) {
            const auto v = _mm256_castps_si256(_mm256_loadu_ps(x + i));
            peak = _mm256_max_epi32(peak, _mm256_and_si256(v, mask));
        }
        auto half = _mm_max_epi32(_mm256_castsi256_si128(peak), _mm256_extracti128_si256(peak, 1));
        half = _mm_max_epi32(half, _mm_srli_si128(half, 8));
        half = _mm_max_epi32(half, _mm_srli_si128(half, 4));
        return _mm_cvtss_f32(_mm_castsi128_ps(half));
    }

    static double maximum(const double* x) noexcept {
        const auto mask = _mm256_set1_epi64x(0x7fffffffffffffffLL);
        auto peak = _mm256_setzero_si256();
        for (int i = 0; i < 32; i += 4) {
            const auto v = _mm256_castpd_si256(_mm256_loadu_pd(x + i));
            peak = max64(peak, _mm256_and_si256(v, mask));
        }
        peak = max64(peak, _mm256_permute4x64_epi64(peak, 0x4e));
        peak = max64(peak, _mm256_permute4x64_epi64(peak, 0xb1));
        return _mm_cvtsd_f64(_mm256_castpd256_pd128(_mm256_castsi256_pd(peak)));
    }

    template<class T>
    static void nearest(const T* x, double scale, Codes& codes) noexcept {
        const T inverse = static_cast<T>(1.0 / scale);
        const auto lo = _mm256_packus_epi32(eight(x, inverse), eight(x + 8, inverse));
        const auto hi = _mm256_packus_epi32(eight(x + 16, inverse), eight(x + 24, inverse));
        // Packs operate separately on the two 128-bit halves.
        const auto bytes = _mm256_permutevar8x32_epi32(
            _mm256_packus_epi16(lo, hi), _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(codes.data()), bytes);
    }

    static bool improves(const double* x, const double* w, const Codes& best, double old_scale,
                         const Codes& trial, double new_scale) noexcept {
        return scalar_improvement(x, w, best, old_scale, trial, new_scale);
    }

    static bool improves(const float* x, const float* w, const Codes& best, double old_scale,
                         const Codes& trial, double new_scale) noexcept {
        const auto table = _mm256_loadu_ps(magnitudes.data());
        auto gains = _mm256_setzero_pd();
        for (std::size_t i = 0; i < block_size; i += 8) {
            const auto lookup = [table, i](const Codes& codes) {
                const auto bits = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(codes.data() + i));
                return _mm256_permutevar8x32_ps(table, _mm256_cvtepu8_epi32(bits));
            };
            const auto previous = lookup(best);
            const auto candidate = lookup(trial);
            const auto accumulate = [&](std::size_t j, __m128 old_q, __m128 new_q) {
                const auto a = _mm256_mul_pd(_mm256_cvtps_pd(old_q), _mm256_set1_pd(old_scale));
                const auto b = _mm256_mul_pd(_mm256_cvtps_pd(new_q), _mm256_set1_pd(new_scale));
                const auto mid = _mm256_mul_pd(_mm256_add_pd(a, b), _mm256_set1_pd(0.5));
                const auto v = _mm_andnot_ps(_mm_set1_ps(-0.0f), _mm_loadu_ps(x + j));
                const auto d = _mm256_sub_pd(_mm256_cvtps_pd(v), mid);
                auto delta = _mm256_mul_pd(_mm256_sub_pd(b, a), d);
                if (w) delta = _mm256_mul_pd(delta, _mm256_cvtps_pd(_mm_loadu_ps(w + j)));
                gains = _mm256_add_pd(gains, delta);
            };
            accumulate(i, _mm256_castps256_ps128(previous), _mm256_castps256_ps128(candidate));
            accumulate(i + 4, _mm256_extractf128_ps(previous, 1), _mm256_extractf128_ps(candidate, 1));
        }
        Gains lanes;
        _mm256_storeu_pd(lanes.data(), gains);
        return positive(lanes);
    }

    static void pack(const Codes& codes, Block& block) noexcept {
        const auto bytes = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(codes.data()));
        const auto pairs = _mm256_maddubs_epi16(bytes, _mm256_set1_epi16(0x1001));
        const auto packed = _mm_packus_epi16(_mm256_castsi256_si128(pairs),
                                             _mm256_extracti128_si256(pairs, 1));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(block.data.data()), packed);
    }
};

template<class T>
void decode_eight(__m128i bytes, T scale, T* output) noexcept {
    const auto codes = _mm256_cvtepu8_epi32(bytes);
    const auto table = _mm256_loadu_ps(magnitudes.data());
    const auto value = _mm256_permutevar8x32_ps(table, codes);
    const auto sign = _mm256_slli_epi32(_mm256_and_si256(codes, _mm256_set1_epi32(8)), 28);
    const auto signed_value = _mm256_xor_ps(value, _mm256_castsi256_ps(sign));
    if constexpr (std::is_same_v<T, float>) {
        _mm256_storeu_ps(output, _mm256_mul_ps(signed_value, _mm256_set1_ps(scale)));
    } else {
        const auto lo = _mm256_cvtps_pd(_mm256_castps256_ps128(signed_value));
        const auto hi = _mm256_cvtps_pd(_mm256_extractf128_ps(signed_value, 1));
        _mm256_storeu_pd(output, _mm256_mul_pd(lo, _mm256_set1_pd(scale)));
        _mm256_storeu_pd(output + 4, _mm256_mul_pd(hi, _mm256_set1_pd(scale)));
    }
}

} // namespace

template<class T>
void avx_encode(const T* input, Block* output, std::size_t count, Options options,
                const T* weights) noexcept {
    encode_blocks<Avx2>(input, output, count, options, weights);
}

template<class T>
void avx_decode(const Block* blocks, T* output, std::size_t count) noexcept {
    const auto mask = _mm_set1_epi8(15);
    for (std::size_t j = 0; j < count; ++j, output += block_size) {
        if (blocks[j].scale == nan_scale) {
            std::fill_n(output, block_size, std::numeric_limits<T>::quiet_NaN());
            continue;
        }
        const T scale = static_cast<T>(scale_value(blocks[j].scale));
        const auto packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blocks[j].data.data()));
        const auto even = _mm_and_si128(packed, mask);
        const auto odd = _mm_and_si128(_mm_srli_epi16(packed, 4), mask);
        const auto lo = _mm_unpacklo_epi8(even, odd);
        const auto hi = _mm_unpackhi_epi8(even, odd);
        decode_eight(lo, scale, output);
        decode_eight(_mm_srli_si128(lo, 8), scale, output + 8);
        decode_eight(hi, scale, output + 16);
        decode_eight(_mm_srli_si128(hi, 8), scale, output + 24);
    }
}

template void avx_encode(const float*, Block*, std::size_t, Options, const float*) noexcept;
template void avx_encode(const double*, Block*, std::size_t, Options, const double*) noexcept;
template void avx_decode(const Block*, float*, std::size_t) noexcept;
template void avx_decode(const Block*, double*, std::size_t) noexcept;

} // namespace mxfp4::detail
