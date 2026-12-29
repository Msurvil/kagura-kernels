// SPDX-License-Identifier: MIT
#include "kernels.hpp"

#include <cstring>
#include <immintrin.h>

namespace q15_dsp::detail {
namespace {

inline __m256i load16(const q15_t* p) noexcept {
    return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
}

inline __m128i load8(const q15_t* p) noexcept {
    return _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
}

inline __m256i broadcast_pair(const q15_t* p) noexcept {
    std::int32_t pair;
    std::memcpy(&pair, p, sizeof(pair));
    return _mm256_set1_epi32(pair);
}

// A pair sum lies in [-2147418112, 2147483648]. Subtracting one with
// wrapping SIMD arithmetic maps even the exceptional +2^31 into int32.
// Restore one per pair after widening, never before it.
inline __m256i biased_madd(__m256i x, __m256i y) noexcept {
    return _mm256_sub_epi32(_mm256_madd_epi16(x, y), _mm256_set1_epi32(1));
}

inline __m256i round_q30(__m256i x) noexcept {
    const auto bias = _mm256_add_epi32(_mm256_set1_epi32(16384), _mm256_srai_epi32(x, 31));
    return _mm256_srai_epi32(_mm256_add_epi32(x, bias), 15);
}

} // namespace

std::int64_t dot_avx2(const q15_t* a, const q15_t* b, std::size_t length) noexcept {
    auto low = _mm256_setzero_si256();
    auto high = _mm256_setzero_si256();
    std::size_t i = 0;
    for (; length - i >= 16; i += 16) {
        const auto pairs = biased_madd(load16(a + i), load16(b + i));
        low = _mm256_add_epi64(low, _mm256_cvtepi32_epi64(_mm256_castsi256_si128(pairs)));
        high = _mm256_add_epi64(high, _mm256_cvtepi32_epi64(_mm256_extracti128_si256(pairs, 1)));
    }
    if (length - i >= 8) {
        const auto pairs = _mm_madd_epi16(load8(a + i), load8(b + i));
        low = _mm256_add_epi64(low, _mm256_cvtepi32_epi64(_mm_sub_epi32(pairs, _mm_set1_epi32(1))));
        i += 8;
    }
    const auto lanes = _mm256_add_epi64(low, high);
    const auto halves = _mm_add_epi64(_mm256_castsi256_si128(lanes), _mm256_extracti128_si256(lanes, 1));
    std::int64_t parts[2];
    _mm_storeu_si128(reinterpret_cast<__m128i*>(parts), halves);
    std::int64_t sum = parts[0] + parts[1] + static_cast<std::int64_t>(i / 2);
    for (; i < length; ++i) sum += static_cast<std::int32_t>(a[i]) * b[i];
    return sum;
}

void fir_avx2(const q15_t* window, const q15_t* taps, q15_t* out,
              std::size_t length, std::size_t count, bool fits_i32) noexcept {
    std::size_t i = 0;
    if (fits_i32) {
        for (; length - i >= 16; i += 16) {
            auto even = _mm256_setzero_si256();
            auto odd = _mm256_setzero_si256();
            std::size_t k = 0;
            for (; k + 1 < count; k += 2) {
                const auto pair = broadcast_pair(taps + k);
                const auto* x = window + i + k;
                even = _mm256_add_epi32(even, _mm256_madd_epi16(load16(x), pair));
                odd = _mm256_add_epi32(odd, _mm256_madd_epi16(load16(x + 1), pair));
            }
            if (k < count) {
                // For an unpaired coefficient use the same final load for both parities.
                const auto x = load16(window + i + k);
                const auto t = _mm256_set1_epi32(static_cast<std::uint16_t>(taps[k]));
                even = _mm256_add_epi32(even, _mm256_madd_epi16(x, t));
                odd = _mm256_add_epi32(odd, _mm256_madd_epi16(x, _mm256_slli_epi32(t, 16)));
            }
            even = round_q30(even);
            odd = round_q30(odd);
            const auto packed = _mm256_packs_epi32(_mm256_unpacklo_epi32(even, odd),
                                                    _mm256_unpackhi_epi32(even, odd));
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + i), packed);
        }
    }
    // Large coefficient norms and partial blocks use exact wide reductions.
    for (; i < length; ++i) out[i] = from_q30(dot_avx2(window + i, taps, count));
}

void biquad_avx2(const BiquadCoefficients& c, BiquadState& s,
                 const q15_t* in, q15_t* out, std::size_t length) noexcept {
    const q15_t coeffs[]{c.b0, c.b1};
    const auto b01 = broadcast_pair(coeffs);
    const auto b2 = _mm256_set1_epi32(c.b2);
    auto history = _mm_set_epi16(s.x1, s.x2, 0, 0, 0, 0, 0, 0);
    std::size_t i = 0;
    for (; length - i >= 8; i += 8) {
        const auto x = load8(in + i);
        const auto x1 = _mm_alignr_epi8(x, history, 14);
        const auto x2 = _mm_alignr_epi8(x, history, 12);
        history = x;
        const auto pairs = _mm256_set_m128i(_mm_unpackhi_epi16(x, x1), _mm_unpacklo_epi16(x, x1));
        const auto first = biased_madd(pairs, b01);
        const auto last = _mm256_mullo_epi32(_mm256_cvtepi16_epi32(x2), b2);
        std::int32_t partial[8], third[8];
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(partial), first);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(third), last);
        // Feedback depends on the previous rounded and saturated output.
        for (std::size_t j = 0; j < 8; ++j) {
            const auto feed = static_cast<std::int64_t>(partial[j]) + 1 + third[j];
            out[i + j] = feedback(c, s, feed);
        }
    }
    if (i != 0) {
        s.x1 = static_cast<q15_t>(_mm_extract_epi16(history, 7));
        s.x2 = static_cast<q15_t>(_mm_extract_epi16(history, 6));
    }
    if (i < length) biquad_scalar(c, s, in + i, out + i, length - i);
}

} // namespace q15_dsp::detail
