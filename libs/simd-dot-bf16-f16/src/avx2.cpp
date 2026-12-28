// SPDX-License-Identifier: MIT
#include "internal.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <immintrin.h>
#include <limits>
#include <type_traits>

namespace simd_dot::detail {
namespace {

template<bool Half>
inline __m256 load8(const u16* p) noexcept {
    const auto bits = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
    if constexpr (Half) return _mm256_cvtph_ps(bits);
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(bits), 16));
}

inline __m256i nan_mask(__m256i bits) noexcept {
    const auto abs = _mm256_and_si256(bits, _mm256_set1_epi32(0x7fffffff));
    return _mm256_cmpgt_epi32(abs, _mm256_set1_epi32(0x7f800000));
}

template<bool Half>
void unpack(const u16* src, float* dst, size_t n) noexcept {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 v = load8<Half>(src + i);
        if constexpr (!Half) {
            // Quiet signaling NaNs explicitly on a pure bitwise conversion.
            const auto bits = _mm256_castps_si256(v);
            const auto quiet = _mm256_and_si256(nan_mask(bits), _mm256_set1_epi32(0x400000));
            v = _mm256_castsi256_ps(_mm256_or_si256(bits, quiet));
        }
        _mm256_storeu_ps(dst + i, v);
    }
    for (; i < n; ++i) dst[i] = Half ? fp16_to_float(src[i]) : bf16_to_float(src[i]);
}

inline __m128i pack_bf16(__m256 v) noexcept {
    const auto bits = _mm256_castps_si256(v);
    const auto upper = _mm256_srli_epi32(bits, 16);
    const auto odd = _mm256_and_si256(upper, _mm256_set1_epi32(1));
    const auto bias = _mm256_add_epi32(odd, _mm256_set1_epi32(0x7fff));
    const auto rounded = _mm256_srli_epi32(_mm256_add_epi32(bits, bias), 16);
    const auto quiet = _mm256_or_si256(upper, _mm256_set1_epi32(0x40));
    const auto result = _mm256_blendv_epi8(rounded, quiet, nan_mask(bits));
    return _mm_packus_epi32(_mm256_castsi256_si128(result), _mm256_extracti128_si256(result, 1));
}

template<bool Half>
void pack(const float* src, u16* dst, size_t n) noexcept {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const auto v = _mm256_loadu_ps(src + i);
        const auto bits = Half ? _mm256_cvtps_ph(v, _MM_FROUND_TO_NEAREST_INT) : pack_bf16(v);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i), bits);
    }
    for (; i < n; ++i) dst[i] = Half ? float_to_fp16(src[i]) : float_to_bf16(src[i]);
}

inline float hsum(__m256 v) noexcept {
    auto s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    return _mm_cvtss_f32(_mm_add_ss(s, _mm_shuffle_ps(s, s, 1)));
}

inline float hmax(__m256 v) noexcept {
    auto s = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_max_ps(s, _mm_movehl_ps(s, s));
    return _mm_cvtss_f32(_mm_max_ss(s, _mm_shuffle_ps(s, s, 1)));
}

template<bool Half>
inline float decode(u16 bits) noexcept {
    if constexpr (Half) return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(bits)));
    return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16);
}

template<bool Half, class T>
inline __m256 madd(const u16* a, const T* b, __m256 sum) noexcept {
    const auto x = load8<Half>(a);
    if constexpr (std::is_same_v<T, float>) return _mm256_fmadd_ps(x, _mm256_loadu_ps(b), sum);
    else return _mm256_fmadd_ps(x, load8<Half>(b), sum);
}

template<bool Half, class T>
float dot(const u16* a, const T* b, size_t n) noexcept {
    __m256 s0 = _mm256_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        s0 = madd<Half>(a + i,      b + i,      s0);
        s1 = madd<Half>(a + i + 8,  b + i + 8,  s1);
        s2 = madd<Half>(a + i + 16, b + i + 16, s2);
        s3 = madd<Half>(a + i + 24, b + i + 24, s3);
    }
    s0 = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
    for (; i + 8 <= n; i += 8) s0 = madd<Half>(a + i, b + i, s0);
    float sum = hsum(s0);
    for (; i < n; ++i) {
        if constexpr (std::is_same_v<T, float>) sum += decode<Half>(a[i]) * b[i];
        else sum += decode<Half>(a[i]) * decode<Half>(b[i]);
    }
    return sum;
}

// Each iteration decodes a weight vector once and uses it for M FMAs.
// Select the register block outside the row loop.
template<bool Half, size_t M>
void gemv_block(const u16* w, const float* x, float* y, size_t rows, size_t cols) noexcept {
    for (size_t r = 0; r < rows; ++r) {
        if constexpr (M == 1) {
            y[r] = dot<Half>(w + r * cols, x, cols);
        } else {
            __m256 sums[M]{};
            size_t c = 0;
            for (; c + 8 <= cols; c += 8) {
                const auto weight = load8<Half>(w + r * cols + c);
                for (size_t j = 0; j < M; ++j) {
                    const auto input = _mm256_loadu_ps(x + j * cols + c);
                    sums[j] = _mm256_fmadd_ps(weight, input, sums[j]);
                }
            }
            float result[M];
            for (size_t j = 0; j < M; ++j) result[j] = hsum(sums[j]);
            for (; c < cols; ++c) {
                const float weight = decode<Half>(w[r * cols + c]);
                for (size_t j = 0; j < M; ++j) result[j] += weight * x[j * cols + c];
            }
            for (size_t j = 0; j < M; ++j) y[j * rows + r] = result[j];
        }
    }
}

template<bool Half>
void gemv(const u16* w, const float* x, float* y, size_t rows, size_t cols, size_t m) noexcept {
    if (cols == 0) {
        if (rows) std::fill_n(y, rows * m, 0.0f);
        return;
    }
    static constexpr decltype(&gemv_block<Half, 1>) blocks[] = {
        gemv_block<Half, 1>, gemv_block<Half, 2>, gemv_block<Half, 3>, gemv_block<Half, 4>,
        gemv_block<Half, 5>, gemv_block<Half, 6>, gemv_block<Half, 7>, gemv_block<Half, 8>
    };
    blocks[m - 1](w, x, y, rows, cols);
}

// exp(x) = 2^k exp(r), |r| <= ln(2)/2. The split constant keeps range
// reduction accurate near the ends of the binary32 exponent range.
inline __m256 exp8(__m256 x) noexcept {
    x = _mm256_max_ps(_mm256_set1_ps(-104.0f), x);
    x = _mm256_min_ps(_mm256_set1_ps(89.0f), x);
    const auto k = _mm256_round_ps(_mm256_mul_ps(x, _mm256_set1_ps(1.4426950408889634f)),
                                  _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    auto r = _mm256_fnmadd_ps(k, _mm256_set1_ps(0.693145751953125f), x);
    r = _mm256_fnmadd_ps(k, _mm256_set1_ps(1.428606765330187e-6f), r);

    // Degree-seven Taylor series evaluated with one rounding per stage.
    auto p = _mm256_set1_ps(1.0f / 5040);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 720));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 120));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 24));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f / 6));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0.5f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));

    // Use two normal powers of two. Only the final multiply may underflow.
    const auto biased = _mm256_add_epi32(_mm256_cvttps_epi32(k), _mm256_set1_epi32(127));
    const auto scale = _mm256_min_epi32(_mm256_max_epi32(biased, _mm256_set1_epi32(1)),
                                        _mm256_set1_epi32(254));
    const auto extra = _mm256_add_epi32(_mm256_sub_epi32(biased, scale), _mm256_set1_epi32(127));
    p = _mm256_mul_ps(p, _mm256_castsi256_ps(_mm256_slli_epi32(extra, 23)));
    return _mm256_mul_ps(p, _mm256_castsi256_ps(_mm256_slli_epi32(scale, 23)));
}

void exp_array(const float* src, float* dst, size_t n) noexcept {
    size_t i = 0;
    for (; i + 8 <= n; i += 8) _mm256_storeu_ps(dst + i, exp8(_mm256_loadu_ps(src + i)));
    for (; i < n; ++i) dst[i] = std::exp(src[i]);
}

template<bool Store>
float exponentials(const float* x, float* out, size_t n, float maximum) noexcept {
    const auto offset = _mm256_set1_ps(maximum);
    BlockSum total;
    size_t i = 0;
    while (i + 16 <= n) {
        const size_t end = std::min(i + 512, n);
        auto a = _mm256_setzero_ps(), b = a;
        for (; i + 16 <= end; i += 16) {
            const auto u = exp8(_mm256_sub_ps(_mm256_loadu_ps(x + i), offset));
            const auto v = exp8(_mm256_sub_ps(_mm256_loadu_ps(x + i + 8), offset));
            a = _mm256_add_ps(a, u);
            b = _mm256_add_ps(b, v);
            if constexpr (Store) {
                _mm256_storeu_ps(out + i, u);
                _mm256_storeu_ps(out + i + 8, v);
            }
        }
        total.add(hsum(_mm256_add_ps(a, b)));
    }
    if (i + 8 <= n) {
        const auto u = exp8(_mm256_sub_ps(_mm256_loadu_ps(x + i), offset));
        total.add(hsum(u));
        if constexpr (Store) _mm256_storeu_ps(out + i, u);
        i += 8;
    }
    for (; i < n; ++i) {
        const float e = std::exp(x[i] - maximum);
        total.add(e);
        if constexpr (Store) out[i] = e;
    }
    return total.sum;
}

// A finite maximum is guaranteed to occur in x.
size_t first_maximum(const float* x, size_t n, float maximum) noexcept {
    const auto peak = _mm256_set1_ps(maximum);
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const auto equal = _mm256_cmp_ps(_mm256_loadu_ps(x + i), peak, _CMP_EQ_OQ);
        const auto mask = static_cast<unsigned>(_mm256_movemask_ps(equal));
        if (mask) return i + static_cast<size_t>(std::countr_zero(mask));
    }
    while (x[i] != maximum) ++i;
    return i;
}

float normalize(const float* x, float* out, size_t n) noexcept {
    auto largest = _mm256_set1_ps(-std::numeric_limits<float>::infinity());
    auto nan = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 8 <= n; i += 8) {
        const auto v = _mm256_loadu_ps(x + i);
        nan = _mm256_or_ps(nan, _mm256_cmp_ps(v, v, _CMP_UNORD_Q));
        largest = _mm256_max_ps(largest, v);
    }
    float maximum = hmax(largest);
    for (; i < n; ++i) {
        if (std::isnan(x[i])) return scalar.normalize(x, out, n);
        maximum = std::max(maximum, x[i]);
    }
    if (_mm256_movemask_ps(nan) || !std::isfinite(maximum)) return scalar.normalize(x, out, n);
    if (!out) {
        // Exclude one unit contribution so tiny tails survive rounding at 1.
        const size_t peak = first_maximum(x, n, maximum);
        const float left = exponentials<false>(x, nullptr, peak, maximum);
        const float right = exponentials<false>(x + peak + 1, nullptr, n - peak - 1, maximum);
        return maximum + std::log1p(left + right);
    }

    const float inv = 1.0f / exponentials<true>(x, out, n, maximum);
    const auto scale = _mm256_set1_ps(inv);
    for (i = 0; i + 8 <= n; i += 8)
        _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_loadu_ps(out + i), scale));
    for (; i < n; ++i) out[i] *= inv;
    return maximum;
}

} // namespace

const Kernels avx2{
    pack<false>, pack<true>, unpack<false>, unpack<true>,
    dot<false>, dot<true>, dot<false>, dot<true>,
    gemv<false>, gemv<true>, normalize, exp_array
};

} // namespace simd_dot::detail
