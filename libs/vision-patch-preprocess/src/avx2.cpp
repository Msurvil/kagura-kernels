// SPDX-License-Identifier: MIT
#include "internal.hpp"

#include <cstring>
#include <immintrin.h>

namespace vision_patch::detail {
namespace {

__m256 cubic8(__m256 a, __m256 b, __m256 c, __m256 d, __m256 t) noexcept {
    const auto half = _mm256_set1_ps(0.5f);
    const auto delta = _mm256_sub_ps(c, b);
    const auto left = _mm256_mul_ps(_mm256_sub_ps(c, a), half);
    const auto right = _mm256_mul_ps(_mm256_sub_ps(d, b), half);
    const auto third = _mm256_sub_ps(_mm256_add_ps(left, right), _mm256_add_ps(delta, delta));
    const auto second = _mm256_sub_ps(_mm256_sub_ps(delta, left), third);
    return _mm256_fmadd_ps(t, _mm256_fmadd_ps(t, _mm256_fmadd_ps(t, third, second), left), b);
}

__m256 lerp8(__m256 b, __m256 c, __m256 t) noexcept {
    return _mm256_fmadd_ps(t, _mm256_sub_ps(c, b), b);
}

__m256i gather_rgb(const Byte* src, int width, __m256i index) noexcept {
    if (width == 1) return _mm256_set1_epi32(src[0] | (src[1] << 8) | (src[2] << 16));
    const auto last = _mm256_set1_epi32(width - 1);
    index = _mm256_min_epi32(_mm256_max_epi32(index, _mm256_setzero_si256()), last);
    // A gather loads four bytes per RGB triple. At the right edge, start one
    // byte earlier and discard that byte, so even the final row needs no guard.
    const auto edge = _mm256_cmpeq_epi32(index, last);
    const auto offset = _mm256_add_epi32(_mm256_mullo_epi32(index, _mm256_set1_epi32(3)), edge);
    const auto words = _mm256_i32gather_epi32(reinterpret_cast<const int*>(src), offset, 1);
    return _mm256_srlv_epi32(words, _mm256_and_si256(edge, _mm256_set1_epi32(8)));
}

__m256 channel(__m256i words, int c) noexcept {
    const auto shifted = _mm256_srl_epi32(words, _mm_cvtsi32_si128(c * 8));
    return _mm256_cvtepi32_ps(_mm256_and_si256(shifted, _mm256_set1_epi32(255)));
}

template<bool Bicubic>
void horizontal(const Byte* src, int sw, int w, ResizeBlock* blocks, int slot) {
    for (int x = 0; x < w; x += 8) {
        auto& block = blocks[x / 8];
        const auto base = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(block.base));
        const auto t = _mm256_loadu_ps(block.fraction);
        const auto get = [&](int i) { return gather_rgb(src, sw, _mm256_add_epi32(base, _mm256_set1_epi32(i))); };
        const auto b = get(0), next = get(1);
        if constexpr (Bicubic) {
            const auto a = get(-1), d = get(2);
            for (int c = 0; c < 3; ++c)
                _mm256_storeu_ps(block.row[slot][c],
                                 cubic8(channel(a, c), channel(b, c), channel(next, c), channel(d, c), t));
        } else {
            for (int c = 0; c < 3; ++c)
                _mm256_storeu_ps(block.row[slot][c], lerp8(channel(b, c), channel(next, c), t));
        }
    }
}

__m256i load_rgb(const Byte* src) noexcept {
    // Overlapping 16-byte loads span exactly 24 bytes.
    const auto first = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src));
    const auto last = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 8));
    const auto mask = _mm_setr_epi8(0,1,2,-1, 3,4,5,-1, 6,7,8,-1, 9,10,11,-1);
    return _mm256_set_m128i(_mm_shuffle_epi8(_mm_srli_si128(last, 4), mask),
                            _mm_shuffle_epi8(first, mask));
}

void store_rgb(Byte* dst, __m256i words) noexcept {
    const auto mask = _mm_setr_epi8(0,1,2, 4,5,6, 8,9,10, 12,13,14, -1,-1,-1,-1);
    const auto triples = _mm256_shuffle_epi8(words, _mm256_broadcastsi128_si256(mask));
    const auto lo = _mm256_castsi256_si128(triples);
    const auto hi = _mm256_extracti128_si256(triples, 1);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst), _mm_or_si128(lo, _mm_slli_si128(hi, 12)));
    _mm_storel_epi64(reinterpret_cast<__m128i*>(dst + 16), _mm_srli_si128(hi, 4));
}

template<bool Bicubic>
void vertical(Byte* dst, int w, const ResizeBlock* blocks, const int* slots, float fraction) {
    const auto t = _mm256_set1_ps(fraction);
    for (int x = 0; x < w; x += 8) {
        const auto& block = blocks[x / 8];
        const auto interpolate = [&](int c) {
            const auto get = [&](int k) { return _mm256_loadu_ps(block.row[slots[k]][c]); };
            __m256 v;
            if constexpr (Bicubic) v = cubic8(get(0), get(1), get(2), get(3), t);
            else v = lerp8(get(0), get(1), t);
            const auto rounded = _mm256_add_ps(v, _mm256_set1_ps(0.5f));
            const auto positive = _mm256_max_ps(_mm256_setzero_ps(), rounded);
            return _mm256_cvttps_epi32(_mm256_min_ps(positive, _mm256_set1_ps(255.0f)));
        };
        const auto rgb = _mm256_or_si256(interpolate(0), _mm256_or_si256(
            _mm256_slli_epi32(interpolate(1), 8), _mm256_slli_epi32(interpolate(2), 16)));
        if (w - x >= 8) {
            store_rgb(dst + 3 * x, rgb);
        } else {
            Byte tail[24];
            store_rgb(tail, rgb);
            std::memcpy(dst + 3 * x, tail, static_cast<std::size_t>(3 * (w - x)));
        }
    }
}

// Software binary16 conversion also works on AVX2/FMA hosts without F16C.
// Variable shifts >= 32 produce zero, covering values below the rounding cutoff.
__m128i binary16x8(__m256 value) noexcept {
    const auto splat = [](int i) { return _mm256_set1_epi32(i); };
    const auto bits = _mm256_castps_si256(value);
    const auto sign = _mm256_and_si256(_mm256_srli_epi32(bits, 16), splat(0x8000));
    const auto mag = _mm256_and_si256(bits, splat(0x7fffffff));
    const auto small = _mm256_cmpgt_epi32(splat(0x38800000), mag);
    const auto shift = _mm256_max_epi32(splat(13), _mm256_sub_epi32(splat(126), _mm256_srli_epi32(mag, 23)));
    const auto mantissa = _mm256_blendv_epi8(_mm256_sub_epi32(mag, splat(0x38000000)),
        _mm256_or_si256(_mm256_and_si256(mag, splat(0x7fffff)), splat(0x800000)), small);
    const auto odd = _mm256_and_si256(_mm256_srlv_epi32(mantissa, shift), splat(1));
    const auto halfway = _mm256_sllv_epi32(splat(1), _mm256_sub_epi32(shift, splat(1)));
    const auto bias = _mm256_add_epi32(_mm256_sub_epi32(halfway, splat(1)), odd);
    const auto rounded = _mm256_srlv_epi32(_mm256_add_epi32(mantissa, bias), shift);
    const auto limited = _mm256_min_epu32(rounded, splat(0x7c00));
    const auto half = _mm256_or_si256(sign, _mm256_blendv_epi8(limited, splat(0x7e00),
        _mm256_cmpgt_epi32(mag, splat(0x7f800000))));
    return _mm_packus_epi32(_mm256_castsi256_si128(half), _mm256_extracti128_si256(half, 1));
}

void store(float* dst, __m256 value) noexcept { _mm256_storeu_ps(dst, value); }
void store(Half* dst, __m256 value) noexcept {
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst), binary16x8(value));
}

struct Converter {
    const Normalization& norm;
    __m256 mean[3], stddev[3];

    Converter(const Normalization& n, bool planar) : norm(n) {
        // A group of 8 interleaved bytes advances the starting channel by two.
        for (std::size_t c = 0; c < 3; ++c) {
            const auto broadcast = [=](const std::array<float, 3>& v) {
                if (planar) return _mm256_set1_ps(v[c]);
                const float a = v[c], b = v[(c + 1) % 3], d = v[(c + 2) % 3];
                return _mm256_setr_ps(a, b, d, a, b, d, a, b);
            };
            mean[c] = broadcast(n.mean);
            stddev[c] = broadcast(n.stddev);
        }
    }

    __m256 normalize(__m256 x, int c) const noexcept {
        const auto unit = _mm256_div_ps(x, _mm256_set1_ps(255.0f));
        return _mm256_div_ps(_mm256_sub_ps(unit, mean[c]), stddev[c]);
    }

    template<class T>
    void planar(const Byte* row, T* out, int w, std::size_t plane) const noexcept {
        int x = 0;
        for (; x <= w - 8; x += 8) {
            const auto words = load_rgb(row + 3 * x);
            for (int c = 0; c < 3; ++c)
                store(out + plane * static_cast<std::size_t>(c) + x, normalize(channel(words, c), c));
        }
        for (; x < w; ++x)
            for (int c = 0; c < 3; ++c)
                out[plane * static_cast<std::size_t>(c) + static_cast<std::size_t>(x)] = normalized<T>(row[3 * x + c], norm, c);
    }

    template<class T>
    void interleaved(const Byte* row, T* out, int count) const noexcept {
        int i = 0;
        for (; i <= count - 8; i += 8) {
            const auto bytes = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(row + i));
            const auto x = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(bytes));
            store(out + i, normalize(x, i % 3));
        }
        for (; i < count; ++i) out[i] = normalized<T>(row[i], norm, i % 3);
    }
};

template<class T>
void pack(Image src, T* dst, Size patch, const Normalization& norm) {
    pack_rows(src, dst, patch, Converter{norm, patch.width == 0});
}

}  // namespace

const Kernels avx2{
    [](const Byte* src, int sw, int w, Filter f, ResizeBlock* blocks, int slot) {
        if (f == Filter::Bicubic) horizontal<true>(src, sw, w, blocks, slot);
        else horizontal<false>(src, sw, w, blocks, slot);
    },
    [](Byte* dst, int w, Filter f, const ResizeBlock* blocks, const int* slots, float t) {
        if (f == Filter::Bicubic) vertical<true>(dst, w, blocks, slots, t);
        else vertical<false>(dst, w, blocks, slots, t);
    },
    pack<float>, pack<Half>
};

}  // namespace vision_patch::detail
