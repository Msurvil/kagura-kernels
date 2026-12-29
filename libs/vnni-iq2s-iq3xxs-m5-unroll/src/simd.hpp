#pragma once

#include "codebooks.hpp"
#include "kernel.hpp"

#include <array>
#include <immintrin.h>

namespace vnni_iq::detail {
namespace {

// Expand each sign mask to eight signed multipliers for VPSIGNB.
template<unsigned N>
constexpr auto make_signs() noexcept {
    std::array<std::int64_t, N> table{};
    for (unsigned i = 0; i < N; ++i) {
        unsigned mask = i;
        if constexpr (N == 128) mask |= (std::popcount(i) & 1u) << 7;
        std::uint64_t word = 0;
        for (unsigned j = 0; j < 8; ++j) {
            word |= std::uint64_t{(mask >> j) & 1u ? 255u : 1u} << (8 * j);
        }
        table[i] = std::bit_cast<std::int64_t>(word);
    }
    return table;
}

alignas(32) constexpr auto signs2 = make_signs<256>();
alignas(32) constexpr auto signs3 = make_signs<128>();

struct group32 {
    __m256i values;
    __m256i scales;
};

template<bool SingleVnni>
constexpr int multiplier(unsigned nibble) noexcept {
    // A single-row VNNI dot occupies only the low int16 of each dword.
    return static_cast<int>((2 * nibble + 1) * (SingleVnni ? 1 : 0x10001));
}

// Each IQ2_S scale byte encodes independent factors for the two halves.
alignas(32) constexpr auto scales2 = [] {
    std::array<std::array<int, 8>, 256> lut{};
    for (unsigned b = 0; b < 256; ++b) {
        for (unsigned i = 0; i < 8; ++i) {
            lut[b][i] = multiplier<false>(i < 4 ? b & 15 : b >> 4);
        }
    }
    return lut;
}();

template<bool SingleVnni>
inline group32 unpack(const iq2_s& w, unsigned g) noexcept {
    const auto* idx = w.qs + 4 * g;
    const auto* sign = idx + 32;
    const auto high = w.qh[g];
    const auto value = [&](unsigned i) {
        return static_cast<std::int64_t>(iq2s_grid[idx[i] + 256 * ((high >> (2 * i)) & 3)]);
    };
    const auto mag = _mm256_set_epi64x(value(3), value(2), value(1), value(0));
    const auto polarity = _mm256_set_epi64x(signs2[sign[3]], signs2[sign[2]],
                                             signs2[sign[1]], signs2[sign[0]]);
    const auto* scale = scales2[w.scales[g]].data();
    auto factors = _mm256_load_si256(reinterpret_cast<const __m256i*>(scale));
    if constexpr (SingleVnni) factors = _mm256_and_si256(factors, _mm256_set1_epi32(0xffff));
    return {_mm256_sign_epi8(mag, polarity), factors};
}

template<bool SingleVnni>
inline group32 unpack(const iq3_xxs& w, unsigned g) noexcept {
    const auto* idx = w.qs + 8 * g;
    const auto value = [&](unsigned i) { return static_cast<int>(iq3xxs_grid[idx[i]]); };
    const auto mag = _mm256_set_epi32(value(7), value(6), value(5), value(4),
                                      value(3), value(2), value(1), value(0));
    const auto bits = metadata(w, g);
    const auto polarity = _mm256_set_epi64x(signs3[(bits >> 21) & 127], signs3[(bits >> 14) & 127],
                                             signs3[(bits >> 7) & 127], signs3[bits & 127]);
    return {_mm256_sign_epi8(mag, polarity), _mm256_set1_epi32(multiplier<SingleVnni>(bits >> 28))};
}

template<class Dot, std::size_t M, std::size_t R, class W>
void tile(problem<W> p, std::size_t row) noexcept {
    __m256 totals[M]{};
    for (std::size_t b = 0; b < p.blocks; ++b) {
        const auto* base = p.weights + row * p.blocks + b;
        __m256i sums[M]{};
        for (unsigned g = 0; g < 8; ++g) {
            const auto first = unpack<Dot::vnni && R == 1>(*base, g);
            auto scales = first.scales;
            __m256i second{};
            if constexpr (R == 2) {
                const auto next = unpack<false>(base[p.blocks], g);
                second = next.values;
                scales = _mm256_unpacklo_epi64(first.scales, next.scales);
            }
            columns<M>([&](auto m) {
                const auto* bytes = p.x[m * p.blocks + b].qs + 32 * g;
                const auto x = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bytes));
                // abs(-128) is 128 as an unsigned byte. Transfer the sign to
                // weights, whose absolute values never exceed 62.
                const auto ax = _mm256_abs_epi8(x);
                const auto a = _mm256_sign_epi8(first.values, x);
                if constexpr (R == 2) {
                    const auto c = _mm256_sign_epi8(second, x);
                    sums[m] = Dot::add_pair(sums[m], ax, a, c, scales);
                } else {
                    sums[m] = Dot::add(sums[m], ax, a, scales);
                }
            });
        }
        const float d0 = from_half(base->d) * scale_unit<W>;
        float d1 = d0;
        if constexpr (R == 2) d1 = from_half(base[p.blocks].d) * scale_unit<W>;
        columns<M>([&](auto m) {
            const float dx = p.x[m * p.blocks + b].d;
            const float a = d0 * dx, c = d1 * dx;
            // Two rows share one accumulator per column. Each 128-bit
            // half has two lanes for row 0 followed by two for row 1.
            const auto scale = _mm256_set_ps(c, c, a, a, c, c, a, a);
            totals[m] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(sums[m]), scale, totals[m]);
        });
    }
    columns<M>([&](auto m) {
        const auto v = totals[m];
        const auto a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
        const auto pairs = _mm_add_ps(a, _mm_shuffle_ps(a, a, _MM_SHUFFLE(2, 3, 0, 1)));
        const auto hi = _mm_movehl_ps(pairs, pairs);
        auto* dest = p.out + m * p.rows + row;
        if constexpr (R == 2) {
            dest[0] = _mm_cvtss_f32(pairs);
            dest[1] = _mm_cvtss_f32(hi);
        } else {
            dest[0] = _mm_cvtss_f32(_mm_add_ss(pairs, hi));
        }
    });
}

template<class Dot, class W>
void simd(problem<W> p, options opts) noexcept {
    run_tiles(p, opts, []<std::size_t M, std::size_t R>(problem<W> op, std::size_t row) {
        tile<Dot, M, R>(op, row);
    });
}

} // namespace
} // namespace vnni_iq::detail
