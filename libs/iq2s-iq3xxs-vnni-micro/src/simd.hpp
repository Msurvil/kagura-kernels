#pragma once

#include "engine.hpp"

#include <immintrin.h>

namespace iq::detail {

template<class Dot>
struct Simd {
    using Sum = __m256;
    struct Group {
        __m256i weights;
        __m256 scale;
    };
    struct Activation {
        __m256i bytes;
        __m256i magnitude;
    };

    static std::int64_t signs(Octet o) noexcept {
        return std::bit_cast<std::int64_t>(sign_table[o.mask]);
    }

    // Returning Group across a call boundary would materialize the two
    // vectors in memory on both the Windows and System V ABIs.
    template<class Traits>
#if defined(_MSC_VER)
    static __forceinline
#else
    [[gnu::always_inline]] static inline
#endif
    Group unpack(const typename Traits::Block& block, unsigned g) noexcept {
        const unsigned meta = Traits::metadata(block, g);
        const auto a = Traits::lookup(block, g, 0, meta);
        const auto b = Traits::lookup(block, g, 1, meta);
        const auto c = Traits::lookup(block, g, 2, meta);
        const auto d = Traits::lookup(block, g, 3, meta);
        const auto mag = _mm256_set_epi64x(d.magnitudes, c.magnitudes, b.magnitudes, a.magnitudes);
        const auto mask = _mm256_set_epi64x(signs(d), signs(c), signs(b), signs(a));
        const auto factors = Traits::multipliers(meta);
        const auto scale = _mm256_set_m128(_mm_set1_ps(float(factors.high)),
                                           _mm_set1_ps(float(factors.low)));
        return {_mm256_sign_epi8(mag, mask), scale};
    }

    static Activation load(const std::int8_t* x) noexcept {
        auto bytes = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x));
#if defined(__GNUC__) && !defined(__clang__)
        // GCC can otherwise spill the load and use two stack operands for
        // abs and sign in unrolled tiles. This constraint emits no instructions.
        __asm__("" : "+x"(bytes));
#endif
        return {bytes, _mm256_abs_epi8(bytes)};
    }

    static void add(Sum& sum, const Group& group, Activation x) noexcept {
        // abs(-128) is 128 as an unsigned byte. Only negate weights (|w| <= 62).
        const auto w = _mm256_sign_epi8(group.weights, x.bytes);
        const auto dots = Dot::apply(x.magnitude, w);
        sum = _mm256_add_ps(sum, _mm256_mul_ps(_mm256_cvtepi32_ps(dots), group.scale));
    }

    static int reduce(Sum sum) noexcept {
        // Each lane is an integer <= 32 * 128 * 62 * 31 < 2^24 in magnitude.
        // The horizontal sum can exceed 2^24, so finish in int32.
        const auto v = _mm256_cvttps_epi32(sum);
        auto s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
        s = _mm_add_epi32(s, _mm_srli_si128(s, 8));
        return _mm_cvtsi128_si32(_mm_add_epi32(s, _mm_srli_si128(s, 4)));
    }
};

} // namespace iq::detail
