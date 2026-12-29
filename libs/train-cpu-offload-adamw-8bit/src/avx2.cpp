#include "internal.hpp"

#include <immintrin.h>

namespace adamw8::detail {
namespace {

inline __m256 splat(float x) noexcept { return _mm256_set1_ps(x); }

inline __m256 absolute(__m256 x) noexcept {
    return _mm256_andnot_ps(splat(-0.0f), x);
}

inline __m256 load8(const Byte* codes) noexcept {
    __m128i bytes = _mm_setzero_si128();
    std::memcpy(&bytes, codes, 8);
    return _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(bytes));
}

inline void store8(Byte* codes, __m256 values) noexcept {
    const __m256i i = _mm256_cvttps_epi32(values);
    const __m128i halves = _mm_packus_epi32(_mm256_castsi256_si128(i), _mm256_extracti128_si256(i, 1));
    const __m128i bytes = _mm_packus_epi16(halves, halves);
    std::memcpy(codes, &bytes, 8);
}

inline float maximum(__m256 x) noexcept {
    __m128 t = _mm_max_ps(_mm256_castps256_ps128(x), _mm256_extractf128_ps(x, 1));
    t = _mm_max_ps(t, _mm_movehl_ps(t, t));
    t = _mm_max_ss(t, _mm_shuffle_ps(t, t, 1));
    return _mm_cvtss_f32(t);
}

inline __m256i thresholds8(std::uint32_t base, std::size_t i) noexcept {
    const auto offsets = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    const auto stride = _mm256_set1_epi32(static_cast<int>(index_stride));
    const auto first = _mm256_set1_epi32(static_cast<int>(base + std::uint32_t(i) * index_stride));
    const auto x = _mm256_add_epi32(first, _mm256_mullo_epi32(offsets, stride));
    return _mm256_mullo_epi32(_mm256_xor_si256(x, _mm256_srli_epi32(x, 15)),
                              _mm256_set1_epi32(static_cast<int>(multiplier)));
}

} // namespace

void avx2_block(Block block, float* w, const float* g, const Parameters& p) noexcept {
    alignas(32) float m[max_block], v[max_block];
    const auto old = read_grid(block.m, block.v);
    Scales next{};
    __m256 peak_m = _mm256_setzero_ps(), peak_v = _mm256_setzero_ps();

    // Decode, update weights with unrounded moments, and reduce both maxima
    // while the only full-precision copy of the block lives on the stack.
    visit_codes<false>(block.layout, block.m, block.v,
        [&](std::size_t begin, std::size_t end, const Byte* cm, const Byte* cv, Levels levels) {
            const auto lm = splat(static_cast<float>(levels.m));
            const auto lv = splat(static_cast<float>(levels.v));
            auto i = begin;
            for (; i + 8 <= end; i += 8) {
                auto x = _mm256_div_ps(_mm256_sub_ps(load8(cm + (i - begin)), lm), lm);
                auto y = _mm256_div_ps(load8(cv + (i - begin)), lv);
                if (old.power_m) x = _mm256_mul_ps(x, absolute(x));
                if (old.power_v) {
                    y = _mm256_mul_ps(y, y);
                    y = _mm256_mul_ps(y, y);
                }
                const auto grad = _mm256_mul_ps(_mm256_loadu_ps(g + i), splat(p.clip));
                x = _mm256_fmadd_ps(splat(p.one_minus_b1), grad,
                    _mm256_mul_ps(splat(p.b1), _mm256_mul_ps(x, splat(old.scales.m))));
                y = _mm256_fmadd_ps(_mm256_mul_ps(splat(p.one_minus_b2), grad), grad,
                    _mm256_mul_ps(splat(p.b2), _mm256_mul_ps(y, splat(old.scales.v))));
                peak_m = _mm256_max_ps(peak_m, absolute(x));
                peak_v = _mm256_max_ps(peak_v, y);
                _mm256_store_ps(m + i, x);
                _mm256_store_ps(v + i, y);

                const auto denom = _mm256_add_ps(_mm256_sqrt_ps(_mm256_mul_ps(y, splat(p.inv_bias2))),
                                                  splat(p.eps));
                const auto direction = _mm256_div_ps(_mm256_mul_ps(x, splat(p.inv_bias1)), denom);
                const auto weight = _mm256_loadu_ps(w + i);
                const auto base = _mm256_fmadd_ps(splat(p.decay_delta), weight, weight);
                _mm256_storeu_ps(w + i, _mm256_fmadd_ps(splat(-p.lr), direction, base));
            }
            for (; i < end; ++i) {
                decode_pair(m[i], v[i], cm[i - begin], cv[i - begin], old, levels);
                update(w[i], m[i], v[i], g[i], p);
                next.m = std::max(next.m, std::abs(m[i]));
                next.v = std::max(next.v, v[i]);
            }
        });

    next.m = std::max(next.m, maximum(peak_m));
    next.v = std::max(next.v, maximum(peak_v));
    const auto grid = write_grid(block, next, m, v);
    const auto sm = splat(next.m == 0 ? 1 : next.m);
    const auto sv = splat(next.v == 0 ? 1 : next.v);

    visit_codes<true>(block.layout, block.m, block.v,
        [&](std::size_t begin, std::size_t end, Byte* cm, Byte* cv, Levels levels) {
            const auto lm = splat(static_cast<float>(levels.m));
            const auto lv = splat(static_cast<float>(levels.v));
            auto i = begin;
            for (; i + 8 <= end; i += 8) {
                const auto original = _mm256_load_ps(m + i);
                auto x = _mm256_div_ps(absolute(original), sm);
                auto y = _mm256_div_ps(_mm256_load_ps(v + i), sv);
                if (grid.power_m) x = _mm256_sqrt_ps(x);
                if (grid.power_v) y = _mm256_sqrt_ps(_mm256_sqrt_ps(y));
                const auto noise = thresholds8(block.noise, i);
                const auto low = _mm256_and_si256(noise, _mm256_set1_epi32(65535));
                const auto high = _mm256_srli_epi32(noise, 16);
                const auto rm = _mm256_mul_ps(_mm256_cvtepi32_ps(low), splat(0x1p-16f));
                const auto rv = _mm256_mul_ps(_mm256_cvtepi32_ps(high), splat(0x1p-16f));
                const auto mx = _mm256_floor_ps(_mm256_add_ps(_mm256_mul_ps(x, lm), rm));
                const auto signed_mx = _mm256_xor_ps(mx, _mm256_and_ps(original, splat(-0.0f)));
                store8(cm + (i - begin), _mm256_add_ps(signed_mx, lm));
                const auto positive = _mm256_cmp_ps(_mm256_load_ps(v + i), _mm256_setzero_ps(), _CMP_GT_OQ);
                const auto minimum = _mm256_and_ps(positive, splat(1));
                store8(cv + (i - begin), _mm256_max_ps(minimum, _mm256_add_ps(_mm256_mul_ps(y, lv), rv)));
            }
            for (; i < end; ++i) {
                encode_pair(cm[i - begin], cv[i - begin], m[i], v[i], grid, levels,
                            thresholds(block.noise, i), true);
            }
        });
}

} // namespace adamw8::detail
