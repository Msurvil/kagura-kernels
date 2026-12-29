#include "kernels.hpp"

#include <immintrin.h>

namespace fp_cvt::detail {
namespace {

inline __m256i splat(int x) noexcept { return _mm256_set1_epi32(x); }

inline __m256i magnitude(__m256i bits) noexcept {
    return _mm256_and_si256(bits, splat(0x7fffffff));
}

inline __m256i nan_mask(__m256i bits) noexcept {
    return _mm256_cmpgt_epi32(magnitude(bits), splat(infinity));
}

inline __m128i pack_words(__m256i lanes) noexcept {
    return _mm_packus_epi32(_mm256_castsi256_si128(lanes), _mm256_extracti128_si256(lanes, 1));
}

inline __m256i expand_e4m3(__m128i bytes) noexcept {
    const auto x = _mm256_cvtepu8_epi32(bytes);
    const auto a = _mm256_and_si256(x, splat(127));
    const auto sign = _mm256_slli_epi32(_mm256_and_si256(x, splat(128)), 24);
    const auto normal = _mm256_add_epi32(_mm256_slli_epi32(a, 20), splat(120 << 23));
    // Exponent zero encodes integer multiples of 2^-9, exact even with FTZ.
    const auto sub = _mm256_castps_si256(
        _mm256_mul_ps(_mm256_cvtepi32_ps(a), _mm256_set1_ps(0x1p-9f)));
    const auto finite = _mm256_blendv_epi8(normal, sub, _mm256_cmpgt_epi32(splat(8), a));
    const auto mag = _mm256_blendv_epi8(finite, splat(0x7ff00000),
                                        _mm256_cmpeq_epi32(a, splat(127)));
    return _mm256_or_si256(sign, mag);
}

template<format From>
inline __m256i load_eight(const storage_t<From>* p) noexcept {
    if constexpr (From == format::fp32) {
        return _mm256_castps_si256(_mm256_loadu_ps(p));
    } else if constexpr (From == format::fp16 || From == format::bf16) {
        const auto words = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
        if constexpr (From == format::fp16) {
            return _mm256_castps_si256(_mm256_cvtph_ps(words));
        } else {
            return _mm256_slli_epi32(_mm256_cvtepu16_epi32(words), 16);
        }
    } else {
        const auto bytes = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p));
        if constexpr (From == format::e5m2) {
            // E5M2 occupies the upper byte of a binary16 encoding.
            const auto halves = _mm_slli_epi16(_mm_cvtepu8_epi16(bytes), 8);
            return _mm256_castps_si256(_mm256_cvtph_ps(halves));
        } else {
            return expand_e4m3(bytes);
        }
    }
}

inline __m256i round_bf16(__m256i bits) noexcept {
    const auto top = _mm256_srli_epi32(bits, 16);
    const auto bias = _mm256_add_epi32(splat(0x7fff), _mm256_and_si256(top, splat(1)));
    const auto rounded = _mm256_srli_epi32(_mm256_add_epi32(bits, bias), 16);
    return _mm256_blendv_epi8(rounded, _mm256_or_si256(top, splat(0x40)), nan_mask(bits));
}

template<format To>
inline __m256i round_fp8(__m256i bits) noexcept {
    using L = layout<To>;
    const auto a = magnitude(bits);
    const auto sign = _mm256_and_si256(_mm256_srli_epi32(bits, 24), splat(128));
    const auto one = splat(1);

    // Rebase and round the normal lanes, including carries across exponents.
    const auto odd = _mm256_and_si256(_mm256_srli_epi32(a, L::shift), one);
    const auto bias = _mm256_add_epi32(odd, splat((1 << (L::shift - 1)) - 1));
    const auto rounded = _mm256_srli_epi32(_mm256_add_epi32(a, bias), L::shift);
    const auto normal = _mm256_sub_epi32(rounded, splat(L::delta << L::fraction));

    // Use an independent right shift for each subnormal lane. AVX2 variable
    // shifts by 32 or more give zero, including the very smallest inputs.
    const auto sig = _mm256_or_si256(_mm256_and_si256(a, splat(0x7fffff)), splat(0x800000));
    const auto distance = _mm256_sub_epi32(splat(L::shift + L::delta + 1),
                                           _mm256_srli_epi32(a, 23));
    const auto half = _mm256_sllv_epi32(one, _mm256_sub_epi32(distance, one));
    const auto low = _mm256_and_si256(_mm256_srlv_epi32(sig, distance), one);
    const auto sub_bias = _mm256_add_epi32(_mm256_sub_epi32(half, one), low);
    const auto sub = _mm256_srlv_epi32(_mm256_add_epi32(sig, sub_bias), distance);
    const auto tiny = _mm256_cmpgt_epi32(splat((L::delta + 1) << 23), a);
    const auto mag = _mm256_min_epi32(_mm256_blendv_epi8(normal, sub, tiny), splat(L::limit));

    auto nan = splat(0x7f);
    if constexpr (To == format::e5m2) {
        nan = _mm256_or_si256(splat(0x7e), _mm256_and_si256(_mm256_srli_epi32(a, 21), one));
    }
    return _mm256_or_si256(sign, _mm256_blendv_epi8(mag, nan, nan_mask(bits)));
}

template<format From, format To>
inline void store_eight(storage_t<To>* p, __m256i bits) noexcept {
    if constexpr (To == format::fp32) {
        if constexpr (From == format::bf16) {
            bits = _mm256_or_si256(bits, _mm256_and_si256(nan_mask(bits), splat(quiet_bit)));
        }
        _mm256_storeu_ps(p, _mm256_castsi256_ps(bits));
    } else if constexpr (To == format::fp16) {
        const auto words = _mm256_cvtps_ph(_mm256_castsi256_ps(bits), _MM_FROUND_TO_NEAREST_INT);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(p), words);
    } else if constexpr (To == format::bf16) {
        // Both FP8 formats fit exactly, and their loads already quiet NaNs.
        const auto words = From == format::e4m3 || From == format::e5m2
                         ? _mm256_srli_epi32(bits, 16) : round_bf16(bits);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(p), pack_words(words));
    } else {
        const auto words = pack_words(round_fp8<To>(bits));
        const auto bytes = _mm_packus_epi16(words, words);
        _mm_storel_epi64(reinterpret_cast<__m128i*>(p), bytes);
    }
}

struct avx2 {
    template<format From, format To>
    static void run(const void* source, void* destination, std::size_t count) noexcept {
        const auto* in = static_cast<const storage_t<From>*>(source);
        auto* out = static_cast<storage_t<To>*>(destination);
        const auto end = count - count % 8;
        // F16C may raise exceptions even with an explicit rounding immediate.
        // Mask traps locally and restore the caller's flags and controls.
        constexpr bool f16c = From == format::fp16 || From == format::e5m2 || To == format::fp16;
        unsigned saved = 0;
        if constexpr (f16c) {
            saved = _mm_getcsr();
            if ((saved & _MM_MASK_MASK) != _MM_MASK_MASK) _mm_setcsr(saved | _MM_MASK_MASK);
        }
        for (std::size_t i = 0; i < end; i += 8) {
            store_eight<From, To>(out + i, load_eight<From>(in + i));
        }
        if constexpr (f16c) _mm_setcsr(saved);
        if (end != count) {
            const auto tail = scalar_kernels[static_cast<unsigned>(From)][static_cast<unsigned>(To)];
            tail(in + end, out + end, count - end);
        }
    }
};

} // namespace

constinit const table avx2_kernels = make_table<avx2>();

} // namespace fp_cvt::detail
