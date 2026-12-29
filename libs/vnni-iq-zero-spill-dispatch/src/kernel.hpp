#pragma once

#include "internal.hpp"

#include <immintrin.h>
#include <utility>

#if defined(_MSC_VER)
#include <intrin.h>
#define IQ_INLINE __forceinline
#define IQ_LEAF __declspec(noinline)
#else
#define IQ_INLINE inline __attribute__((always_inline))
#define IQ_LEAF __attribute__((noinline))
#endif

namespace vnni_iq::detail {
namespace {

using Vec = __m256i;

template<unsigned Size>
struct Bank { Vec v[Size]; };

template<unsigned... I>
using Sequence = std::integer_sequence<unsigned, I...>;

template<unsigned N>
using Indices = std::make_integer_sequence<unsigned, N>;

// Preserve the per-step load order. Otherwise the optimizer can move
// activations for several consecutive chunks into the same live range.
IQ_INLINE Vec load(const std::uint8_t* p) noexcept {
#if defined(_MSC_VER)
    _ReadWriteBarrier();
#endif
#if defined(_MSC_VER) || defined(IQ_SANITIZE)
    return _mm256_loadu_si256(reinterpret_cast<const Vec*>(p));
#else
    Vec value;
    asm volatile("vmovdqu {%1, %0|%0, %1}" : "=x"(value) : "m"(*reinterpret_cast<const __m256i_u*>(p)));
    return value;
#endif
}

template<Format F, bool Second = false>
IQ_INLINE Vec table() noexcept {
    alignas(32) static constexpr auto data = [] {
        std::array<std::int8_t, 32> out{};
        const auto* values = F == Format::iq2 ? two :
                             F == Format::iq3 ? three : Second ? pair_b : pair_a;
        for (unsigned i = 0; i < 32; ++i) out[i] = values[i % (F == Format::iq2 ? 4 : 8)];
        return out;
    }();
    return _mm256_load_si256(reinterpret_cast<const Vec*>(data.data()));
}

// A memory operand prevents the uncommon split fields from hoisting
// additional vector constants into the register file for the entire loop.
template<unsigned Mask>
IQ_INLINE Vec masked(Vec x) noexcept {
#if defined(_MSC_VER)
    return _mm256_and_si256(x, _mm256_set1_epi8(Mask));
#else
    alignas(32) static constexpr auto bytes = [] {
        std::array<std::uint8_t, 32> data{};
        data.fill(Mask);
        return data;
    }();
    asm("vpand {%1, %0, %0|%0, %0, %1}" : "+x"(x) : "m"(bytes));
    return x;
#endif
}

template<Format F, unsigned G>
IQ_INLINE Vec decode(const std::uint8_t* block, Vec lut, Vec mask) noexcept {
    Vec index;
    if constexpr (F == Format::iq2) {
        index = masked<3>(_mm256_srli_epi16(load(block), 2 * G));
    } else if constexpr (G < 6) {
        auto raw = _mm256_srli_epi16(load(block + G / 2 * 32), 3 * (G % 2));
        if constexpr (F == Format::iq1_5) index = masked<7>(raw);
        else index = _mm256_and_si256(raw, mask);
    } else {
        const auto lo = masked<3>(_mm256_srli_epi16(load(block + (G - 6) * 32), 6));
        const auto hi = masked<4>(_mm256_srli_epi16(load(block + 64), G - 2));
        index = _mm256_or_si256(lo, hi);
    }
    auto result = _mm256_shuffle_epi8(lut, index);
#if !defined(_MSC_VER)
    asm volatile("" : "+x"(result));
#endif
    return result;
}

template<bool Vnni>
IQ_INLINE Vec dot(Vec sum, Vec a, Vec w) noexcept {
#if defined(IQ_VNNI)
    if constexpr (Vnni) {
        sum = _mm256_dpbusd_avx_epi32(sum, a, w);
#if !defined(_MSC_VER)
        asm volatile("" : "+x"(sum));
#endif
        return sum;
    }
#endif
#if !defined(_MSC_VER)
    // Issue the three operations as a single unit so the compiler cannot
    // reassociate additions and retain an entire block of partial products.
    Vec tmp;
    const auto ones = _mm256_set1_epi16(1);
    asm volatile("vpmaddubsw {%3, %2, %1|%1, %2, %3}\n\t"
                 "vpmaddwd {%4, %1, %1|%1, %1, %4}\n\t"
                 "vpaddd {%1, %0, %0|%0, %0, %1}"
                 : "+x"(sum), "=&x"(tmp) : "x"(a), "x"(w), "x"(ones));
    return sum;
#else
    const auto pairs = _mm256_maddubs_epi16(a, w);
    return _mm256_add_epi32(sum, _mm256_madd_epi16(pairs, _mm256_set1_epi16(1)));
#endif
}

IQ_INLINE std::int32_t reduce(Vec v) noexcept {
    auto x = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    x = _mm_add_epi32(x, _mm_srli_si128(x, 8));
    x = _mm_add_epi32(x, _mm_srli_si128(x, 4));
    return _mm_cvtsi128_si32(x);
}

template<bool Vnni, unsigned R, unsigned T, unsigned... I>
IQ_INLINE void accumulate(Bank<T> const& acts, Vec w, Vec* sums, Sequence<I...>) noexcept {
    ((sums[R * T + I] = dot<Vnni>(sums[R * T + I], acts.v[I], w)), ...);
}

template<Format F, bool Vnni, unsigned Chunk, unsigned... Rows, unsigned... Tokens>
IQ_INLINE void step(const Slice& s, std::size_t b, Vec* sums, Vec lut, Vec aux,
                    Sequence<Rows...>, Sequence<Tokens...> tokens) noexcept {
    constexpr unsigned group = F == Format::iq1_5 ? Chunk / 2 : Chunk;
    const auto codes = (F == Format::iq1_5 && Chunk % 2) ? aux : lut;
    const auto* a = s.activations + b * block_columns(F) + Chunk * 32;
    const Bank<sizeof...(Tokens)> acts{{load(a + Tokens * s.columns)...}};
    const auto* p = s.weights + b * block_bytes(F);
    (accumulate<Vnni, Rows>(acts, decode<F, group>(p + Rows * s.weight_stride, codes, aux),
                            sums, tokens), ...);
}

template<Format F, bool Vnni, unsigned R, unsigned T, unsigned... Chunks>
IQ_INLINE void block(const Slice& s, std::size_t b, Vec* sums, Vec lut, Vec aux,
                     Sequence<Chunks...>) noexcept {
    (step<F, Vnni, Chunks>(s, b, sums, lut, aux, Indices<R>{}, Indices<T>{}), ...);
}

template<unsigned T, unsigned... I>
IQ_INLINE void store(const Slice& s, const Vec* sums, Sequence<I...>) noexcept {
    ((s.output[I / T * s.tokens + I % T] = reduce(sums[I])), ...);
}

template<Format F, unsigned R, unsigned T, bool Vnni>
IQ_LEAF void kernel(const Slice& s) noexcept {
    Bank<R * T> sums{};
    constexpr unsigned count = block_columns(F);
    const auto lut = table<F>();
    const auto aux = F == Format::iq1_5 ? table<F, true>() : _mm256_set1_epi8(7);
    for (std::size_t b = 0; b < s.columns / count; ++b)
        block<F, Vnni, R, T>(s, b, sums.v, lut, aux, Indices<count / 32>{});
    store<T>(s, sums.v, Indices<R * T>{});
}

template<Format F, unsigned R, unsigned T, bool Forced, bool Vnni>
constexpr Kernel select() noexcept {
    if constexpr (Forced || YmmRegisterBudgetModel::accepts(F, R, T) ||
                  (R == 1 && T == 3 && YmmRegisterBudgetModel::count(F, R, T).fits()))
        return &kernel<F, R, T, Vnni>;
    return nullptr;
}

template<Format F, unsigned R, bool Forced, bool Vnni>
Kernel width(unsigned t) noexcept {
    switch (t) {
    case 1: return select<F, R, 1, Forced, Vnni>();
    case 2: return select<F, R, 2, Forced, Vnni>();
    case 3: return select<F, R, 3, false, Vnni>();
    case 4: return select<F, R, 4, Forced, Vnni>();
    case 5: return select<F, R, 5, Forced, Vnni>();
    case 8: return select<F, R, 8, Forced, Vnni>();
    default: return nullptr;
    }
}

template<Format F, bool Forced, bool Vnni>
Kernel shape(unsigned r, unsigned t) noexcept {
    switch (r) {
    case 1: return width<F, 1, Forced, Vnni>(t);
    case 2: return width<F, 2, Forced, Vnni>(t);
    case 4: return width<F, 4, Forced, Vnni>(t);
    default: return nullptr;
    }
}

template<bool Forced, bool Vnni>
Kernel lookup(Format f, unsigned r, unsigned t) noexcept {
    switch (f) {
    case Format::iq1_5: return shape<Format::iq1_5, Forced, Vnni>(r, t);
    case Format::iq2: return shape<Format::iq2, Forced, Vnni>(r, t);
    case Format::iq3: return shape<Format::iq3, Forced, Vnni>(r, t);
    default: return nullptr;
    }
}

} // namespace
} // namespace vnni_iq::detail
