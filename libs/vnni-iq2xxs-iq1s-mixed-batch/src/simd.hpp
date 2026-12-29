#pragma once

#include "kernel.hpp"
#include "blocks.hpp"

#include <immintrin.h>

namespace vnni_iq::detail {
namespace {

// Four independent 8-byte lookups. No 32-byte load can cross a grid boundary.
template<std::size_t N>
inline __m256i lookup(const std::array<std::uint64_t, N>& table,
                      unsigned a, unsigned b, unsigned c, unsigned d) noexcept {
    return _mm256_set_epi64x(std::bit_cast<std::int64_t>(table[d]),
                              std::bit_cast<std::int64_t>(table[c]),
                              std::bit_cast<std::int64_t>(table[b]),
                              std::bit_cast<std::int64_t>(table[a]));
}

inline __m256i products(__m256i weights, __m256i q, int odd) noexcept {
    // Transform signed q to unsigned q + 128, subtracting the bias dot.
    // Negating q instead would break on -128. Even before bias correction
    // a pair is bounded by 2 * 255 * 43 = 21930, so maddubs never saturates.
    const auto bias = _mm256_set1_epi8(-128);
    const auto u = _mm256_xor_si256(q, bias);
#if defined(VNNI_IQ_USE_VNNI)
    const auto zero = _mm256_setzero_si256();
    const auto dot = _mm256_dpbusd_avx_epi32(zero, u, weights);
    const auto offset = _mm256_dpbusd_avx_epi32(zero, bias, weights);
    // A corrected four-element dot fits in int16 (4 * 128 * 43).
    // Multiply only the low half of each dword, ignoring sign extension.
    return _mm256_madd_epi16(_mm256_sub_epi32(dot, offset), _mm256_set1_epi32(odd));
#else
    const auto dot = _mm256_maddubs_epi16(u, weights);
    const auto offset = _mm256_maddubs_epi16(bias, weights);
    return _mm256_madd_epi16(_mm256_sub_epi16(dot, offset),
                             _mm256_set1_epi16(static_cast<short>(odd)));
#endif
}

inline int horizontal_sum(__m256i v) noexcept {
    auto s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s = _mm_add_epi32(s, _mm_srli_si128(s, 8));
    s = _mm_add_epi32(s, _mm_srli_si128(s, 4));
    return _mm_cvtsi128_si32(s);
}

template<Format F>
float dot(const std::byte* row, std::span<const Q8K> x) noexcept {
    auto sum = _mm_setzero_ps();
    for (const Q8K& a : x) {
        auto total = _mm256_setzero_si256();
        for (unsigned g = 0; g < 8; ++g) {
            __m256i w;
            int odd;
            if constexpr (F == Format::iq2_xxs) {
                const auto* p = row + 2 + 8 * g;
                const unsigned m = load32(p + 4);
                const auto mag = lookup(iq2_grid, std::to_integer<unsigned>(p[0]),
                                        std::to_integer<unsigned>(p[1]),
                                        std::to_integer<unsigned>(p[2]),
                                        std::to_integer<unsigned>(p[3]));
                const auto signs = lookup(iq2_signs, m & 127, (m >> 7) & 127,
                                          (m >> 14) & 127, (m >> 21) & 127);
                w = _mm256_sign_epi8(mag, signs);
                odd = 2 * static_cast<int>(m >> 28) + 1;
            } else {
                const auto* p = row + 2 + 4 * g;
                const unsigned m = load16(row + 34 + 2 * g);
                const auto grid = lookup(iq1_grid,
                    std::to_integer<unsigned>(p[0]) | ((m << 8) & 0x700),
                    std::to_integer<unsigned>(p[1]) | ((m << 5) & 0x700),
                    std::to_integer<unsigned>(p[2]) | ((m << 2) & 0x700),
                    std::to_integer<unsigned>(p[3]) | ((m >> 1) & 0x700));
                // Shift bytes independently and add the signed 1/8 correction.
                const auto times8 = _mm256_and_si256(_mm256_slli_epi16(grid, 3),
                                                      _mm256_set1_epi8(-8));
                w = _mm256_add_epi8(times8, _mm256_set1_epi8(m & 0x8000 ? -1 : 1));
                odd = 2 * static_cast<int>((m >> 12) & 7) + 1;
            }
            const auto q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a.qs + 32 * g));
            total = _mm256_add_epi32(total, products(w, q, odd));
        }
        // The largest possible whole-block sum is 256 * 128 * 43 * 31.
        const float scale = (half(load16(row)) * 0.125f) * a.d;
        sum = _mm_fmadd_ss(_mm_cvtsi32_ss(_mm_setzero_ps(), horizontal_sum(total)),
                           _mm_set_ss(scale), sum);
        row += block_bytes(F);
    }
    return _mm_cvtss_f32(sum);
}

} // namespace
} // namespace vnni_iq::detail
