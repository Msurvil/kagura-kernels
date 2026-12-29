#include "kernels.hpp"

#include <algorithm>
#include <cmath>
#include <immintrin.h>
#include <limits>

namespace rmsnorm_q8::detail {
namespace {

inline __m256d load4(const float* p) noexcept {
    return _mm256_cvtps_pd(_mm_loadu_ps(p));
}

inline __m256d load4(const BFloat16* p) noexcept {
    const auto words = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p));
    const auto bits = _mm_slli_epi32(_mm_cvtepu16_epi32(words), 16);
    return _mm256_cvtps_pd(_mm_castsi128_ps(bits));
}

struct Inverse {
    double value;
    float fast;
};

template<class Input>
inline Inverse inverse_rms(const Input* x, std::size_t width, float epsilon) noexcept {
    // Every finite FP32 square is exact in FP64, even at the ends of the range.
    __m256d s0 = _mm256_setzero_pd();
    __m256d s1 = s0, s2 = s0, s3 = s0;
    for (std::size_t i = 0; i < width; i += 16) {
        const auto a = load4(x + i);
        const auto b = load4(x + i + 4);
        const auto c = load4(x + i + 8);
        const auto d = load4(x + i + 12);
        s0 = _mm256_fmadd_pd(a, a, s0);
        s1 = _mm256_fmadd_pd(b, b, s1);
        s2 = _mm256_fmadd_pd(c, c, s2);
        s3 = _mm256_fmadd_pd(d, d, s3);
    }
    const auto sums = _mm256_add_pd(_mm256_add_pd(s0, s1), _mm256_add_pd(s2, s3));
    const auto pair = _mm_add_pd(_mm256_castpd256_pd128(sums), _mm256_extractf128_pd(sums, 1));
    const double total = _mm_cvtsd_f64(_mm_add_sd(pair, _mm_unpackhi_pd(pair, pair)));
    const double ms = total / static_cast<double>(width) + epsilon;
    const double inv = ms == 0 ? 0 : 1.0 / std::sqrt(ms);
    return {inv, inv >= 0x1p-48 && inv <= 0x1p48 ? static_cast<float>(inv) : 0.0f};
}

inline __m128 wide4(__m128 x, __m128 gamma, __m256d inv) noexcept {
    const auto normalized = _mm256_mul_pd(_mm256_cvtps_pd(x), inv);
    const auto y = _mm256_mul_pd(normalized, _mm256_cvtps_pd(gamma));
    constexpr double limit = std::numeric_limits<float>::max();
    return _mm256_cvtpd_ps(_mm256_min_pd(_mm256_set1_pd(limit),
                                         _mm256_max_pd(_mm256_set1_pd(-limit), y)));
}

inline __m256 wide8(__m256 x, __m256 gamma, __m256d inv) noexcept {
    const auto lo = wide4(_mm256_castps256_ps128(x), _mm256_castps256_ps128(gamma), inv);
    const auto hi = wide4(_mm256_extractf128_ps(x, 1), _mm256_extractf128_ps(gamma, 1), inv);
    return _mm256_insertf128_ps(_mm256_castps128_ps256(lo), hi, 1);
}

struct Vectors {
    __m256 a, b, c, d;
};

inline __m256 load8(const float* p) noexcept {
    return _mm256_loadu_ps(p);
}

inline __m256 load8(const BFloat16* p) noexcept {
    const auto words = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(words), 16));
}

template<class Input>
inline Vectors load32(const Input* p) noexcept {
    return {load8(p), load8(p + 8), load8(p + 16), load8(p + 24)};
}

// Shift the biased exponents [95,158] to [0,63]. In this range the top
// two exponent bits are clear, independent of sign and mantissa.
inline __m256i exponents(Vectors v) noexcept {
    const auto bias = _mm256_set1_epi32(95 << 23);
    const auto a = _mm256_sub_epi32(_mm256_castps_si256(v.a), bias);
    const auto b = _mm256_sub_epi32(_mm256_castps_si256(v.b), bias);
    const auto c = _mm256_sub_epi32(_mm256_castps_si256(v.c), bias);
    const auto d = _mm256_sub_epi32(_mm256_castps_si256(v.d), bias);
    return _mm256_or_si256(_mm256_or_si256(a, b), _mm256_or_si256(c, d));
}

template<class Input>
inline Vectors normalize32(const Input* x, const float* gamma, Inverse inv) noexcept {
    const auto v = load32(x);
    const auto g = load32(gamma);
    const auto bits = _mm256_or_si256(exponents(v), exponents(g));
    // With |x|, |gamma| in [2^-32,2^32) and inv in [2^-48,2^48],
    // both products and the nonzero scale stay in the normal FP32 range.
    if (inv.fast != 0 && _mm256_testz_si256(bits, _mm256_set1_epi32(0x60000000))) {
        const auto r = _mm256_set1_ps(inv.fast);
        return {_mm256_mul_ps(_mm256_mul_ps(v.a, r), g.a),
                _mm256_mul_ps(_mm256_mul_ps(v.b, r), g.b),
                _mm256_mul_ps(_mm256_mul_ps(v.c, r), g.c),
                _mm256_mul_ps(_mm256_mul_ps(v.d, r), g.d)};
    }
    const auto r = _mm256_set1_pd(inv.value);
    return {wide8(v.a, g.a, r), wide8(v.b, g.b, r),
            wide8(v.c, g.c, r), wide8(v.d, g.d, r)};
}

inline float peak32(__m256 a, __m256 b, __m256 c, __m256 d) noexcept {
    const auto sign = _mm256_set1_ps(-0.0f);
    const auto ab = _mm256_max_ps(_mm256_andnot_ps(sign, a), _mm256_andnot_ps(sign, b));
    const auto cd = _mm256_max_ps(_mm256_andnot_ps(sign, c), _mm256_andnot_ps(sign, d));
    const auto m = _mm256_max_ps(ab, cd);
    const auto four = _mm_max_ps(_mm256_castps256_ps128(m), _mm256_extractf128_ps(m, 1));
    const auto two = _mm_max_ps(four, _mm_movehl_ps(four, four));
    return _mm_cvtss_f32(_mm_max_ss(two, _mm_shuffle_ps(two, two, 1)));
}

inline int sum_bytes(__m256i bytes) noexcept {
    // Multiply by unsigned ones and add signed byte pairs. No pair can saturate.
    const auto pairs = _mm256_maddubs_epi16(_mm256_set1_epi8(1), bytes);
    const auto quads = _mm256_madd_epi16(pairs, _mm256_set1_epi16(1));
    const auto four = _mm_add_epi32(_mm256_castsi256_si128(quads), _mm256_extracti128_si256(quads, 1));
    const auto two = _mm_add_epi32(four, _mm_srli_si128(four, 8));
    return _mm_cvtsi128_si32(_mm_add_epi32(two, _mm_srli_si128(two, 4)));
}

inline void quantize(Vectors y, Block& out) noexcept {
    const auto [a, b, c, d] = y;
    const float peak = peak32(a, b, c, d);
    if (peak == 0) {
        out = {};
        return;
    }
    out.scale = std::max(std::numeric_limits<float>::denorm_min(), peak / 127.0f);
    const auto divisor = _mm256_set1_ps(out.scale);
    const auto qa = _mm256_cvtps_epi32(_mm256_div_ps(a, divisor));
    const auto qb = _mm256_cvtps_epi32(_mm256_div_ps(b, divisor));
    const auto qc = _mm256_cvtps_epi32(_mm256_div_ps(c, divisor));
    const auto qd = _mm256_cvtps_epi32(_mm256_div_ps(d, divisor));
    const auto ab = _mm256_packs_epi32(qa, qb);
    const auto cd = _mm256_packs_epi32(qc, qd);
    // The signed packs saturate to [-128,127] and work within 128-bit lanes.
    const auto packed = _mm256_max_epi8(_mm256_packs_epi16(ab, cd), _mm256_set1_epi8(-127));
    const auto order = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(out.q), _mm256_permutevar8x32_epi32(packed, order));
    out.sum = sum_bytes(packed);
}

} // namespace

template<class Input>
void run_fused(Shape shape, const Input* x, const float* gamma, Block* output) noexcept {
    for (std::size_t row = 0; row < shape.rows; ++row) {
        const auto inv = inverse_rms(x, shape.width, shape.epsilon);
        for (std::size_t i = 0; i < shape.width; i += block_size) {
            quantize(normalize32(x + i, gamma + i, inv), *output++);
        }
        x += shape.width;
    }
}

template<class Input>
void run_unfused(Shape shape, const Input* x, const float* gamma, Block* output,
                 float* workspace) noexcept {
    for (std::size_t row = 0; row < shape.rows; ++row) {
        const auto inv = inverse_rms(x, shape.width, shape.epsilon);
        float* y = workspace + row * shape.width;
        for (std::size_t i = 0; i < shape.width; i += block_size) {
            const auto [a, b, c, d] = normalize32(x + i, gamma + i, inv);
            _mm256_storeu_ps(y + i, a);
            _mm256_storeu_ps(y + i + 8, b);
            _mm256_storeu_ps(y + i + 16, c);
            _mm256_storeu_ps(y + i + 24, d);
        }
        x += shape.width;
    }
    for (std::size_t i = 0; i < shape.rows * shape.width; i += block_size) {
        quantize(load32(workspace + i), *output++);
    }
}

template void run_fused<float>(Shape, const float*, const float*, Block*) noexcept;
template void run_fused<BFloat16>(Shape, const BFloat16*, const float*, Block*) noexcept;
template void run_unfused<float>(Shape, const float*, const float*, Block*, float*) noexcept;
template void run_unfused<BFloat16>(Shape, const BFloat16*, const float*, Block*, float*) noexcept;

} // namespace rmsnorm_q8::detail
