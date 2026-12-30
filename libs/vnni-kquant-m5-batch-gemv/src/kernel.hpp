#pragma once
#include "internal.hpp"
#include <algorithm>
#include <immintrin.h>
#include <type_traits>
#include <utility>

#ifdef _MSC_VER
#define KQ_INLINE __forceinline
#define KQ_NOINLINE __declspec(noinline)
#define KQ_LAMBDA
#else
#define KQ_INLINE inline __attribute__((always_inline))
#define KQ_NOINLINE __attribute__((noinline))
#define KQ_LAMBDA __attribute__((always_inline))
#endif

namespace kquant::detail {
namespace {

template<class F, std::size_t... I>
KQ_INLINE void expand(F f, std::index_sequence<I...>) noexcept {
    (f(std::integral_constant<std::size_t, I>{}), ...);
}

template<std::size_t N, class F>
KQ_INLINE void each(F f) noexcept {
    expand(f, std::make_index_sequence<N>{});
}

KQ_INLINE __m256i load(const void* data) noexcept {
    return _mm256_loadu_si256(static_cast<const __m256i*>(data));
}

// One 32-bit lane per sub-block, four consecutive bytes per stripe.
struct alignas(32) Panel {
    __m256i stripe[8];
    __m256 scale, sum;
};

// Read adjacent scale/sum fields together. Each half of the result contains
// two scales followed by their two integer sums.
KQ_INLINE __m256i metadata(const Q8_1* q) noexcept {
    const auto pair = [](const Q8_1* a) {
        return _mm_unpacklo_epi64(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(&a[0].scale)),
                                  _mm_loadl_epi64(reinterpret_cast<const __m128i*>(&a[1].scale)));
    };
    const auto mixed = _mm256_set_m128i(pair(q + 4), pair(q));
    const auto order = _mm_setr_epi8(0,1,2,3, 8,9,10,11, 4,5,6,7, 12,13,14,15);
    return _mm256_shuffle_epi8(mixed, _mm256_broadcastsi128_si256(order));
}

inline void prepare(const Q8_1* q, Panel& p) noexcept {
    __m256i pairs[8], quads[8];
    each<4>([&](auto i) KQ_LAMBDA {
        const auto a = load(q[2 * i].qs), b = load(q[2 * i + 1].qs);
        pairs[2 * i] = _mm256_unpacklo_epi32(a, b);
        pairs[2 * i + 1] = _mm256_unpackhi_epi32(a, b);
    });
    each<2>([&](auto half) KQ_LAMBDA {
        constexpr auto k = 4 * half;
        quads[k]     = _mm256_unpacklo_epi64(pairs[k], pairs[k + 2]);
        quads[k + 1] = _mm256_unpackhi_epi64(pairs[k], pairs[k + 2]);
        quads[k + 2] = _mm256_unpacklo_epi64(pairs[k + 1], pairs[k + 3]);
        quads[k + 3] = _mm256_unpackhi_epi64(pairs[k + 1], pairs[k + 3]);
    });
    each<4>([&](auto i) KQ_LAMBDA {
        p.stripe[i] = _mm256_permute2x128_si256(quads[i], quads[i + 4], 0x20);
        p.stripe[i + 4] = _mm256_permute2x128_si256(quads[i], quads[i + 4], 0x31);
    });
    const auto a = metadata(q), b = metadata(q + 2);
    p.scale = _mm256_castsi256_ps(_mm256_unpacklo_epi64(a, b));
    p.sum = _mm256_cvtepi32_ps(_mm256_unpackhi_epi64(a, b));
}

template<int Shift>
KQ_INLINE __m256i high_bits(__m256i x, int mask) noexcept {
    if constexpr (Shift > 0) x = _mm256_slli_epi16(x, Shift);
    if constexpr (Shift < 0) x = _mm256_srli_epi16(x, -Shift);
    return _mm256_and_si256(x, _mm256_set1_epi8(static_cast<char>(mask)));
}

template<int S, Weight W>
KQ_INLINE __m256i unpack(const W& w) noexcept {
    auto x = load(w.low + 32 * (S / 2));
    if constexpr (S % 2) x = _mm256_srli_epi16(x, 4);
    x = _mm256_and_si256(x, _mm256_set1_epi8(15));
    if constexpr (std::same_as<W, SB5>)
        x = _mm256_or_si256(x, high_bits<4 - S>(load(w.high), 16));
    if constexpr (std::same_as<W, SB6>)
        x = _mm256_or_si256(x, high_bits<4 - 2 * (S % 4)>(load(w.high + 32 * (S / 4)), 48));
    return x;
}

template<class Byte>
KQ_INLINE __m256 factors(const Byte* bytes, float factor) noexcept {
    const auto x = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(bytes));
    const auto ints = std::is_signed_v<Byte> ? _mm256_cvtepi8_epi32(x) : _mm256_cvtepu8_epi32(x);
    return _mm256_mul_ps(_mm256_cvtepi32_ps(ints), _mm256_set1_ps(factor));
}

KQ_INLINE float reduce(__m256 sum) noexcept {
    const auto s = _mm_add_ps(_mm256_castps256_ps128(sum), _mm256_extractf128_ps(sum, 1));
    const auto pairs = _mm_add_ps(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(_mm_add_ss(pairs, _mm_movehl_ps(pairs, pairs)));
}

template<class V>
KQ_INLINE V completed(V dot) noexcept {
#if defined(__GNUC__) && !defined(_MSC_VER)
    // Keep the scheduler from extending the lifetimes of partial products
    // across stripes. The constraint generates no instructions.
#ifdef __clang__
    asm volatile("" : "+x"(dot) : : "memory");
#else
    asm("" : "+x"(dot));
#endif
#endif
    return dot;
}

template<Weight W, int N>
KQ_INLINE void block(const W& w, const Panel* x, __m256* accum) noexcept {
    __m256i dots[N]{};
    each<8>([&](auto stripe) KQ_LAMBDA {
        const auto codes = unpack<stripe>(w);
        each<N>([&](auto m) KQ_LAMBDA {
            dots[m] = completed(dot4(dots[m], codes, x[m * slice_blocks].stripe[stripe]));
        });
    });
    const auto scale = factors(w.scales, w.scale);
    __m256 bias;
    if constexpr (std::same_as<W, SB6>) bias = _mm256_mul_ps(scale, _mm256_set1_ps(32.f));
    else bias = factors(w.mins, w.min_scale);
    each<N>([&](auto m) KQ_LAMBDA {
        const auto& q = x[m * slice_blocks];
        const auto product = _mm256_mul_ps(_mm256_mul_ps(scale, q.scale), _mm256_cvtepi32_ps(dots[m]));
        const auto offset = _mm256_mul_ps(_mm256_mul_ps(bias, q.scale), q.sum);
        accum[m] = _mm256_add_ps(accum[m], _mm256_sub_ps(product, offset));
#ifdef __clang__
        accum[m] = completed(accum[m]);
#endif
    });
}

// Complete one row's integer products before opening those of the next row.
template<Weight W, int R, int N>
KQ_NOINLINE void micro(const W* w, std::size_t width, const Panel* x, std::size_t count,
                       float* y, std::size_t pitch, bool add) noexcept {
    __m256 accum[R][N]{};
    for (std::size_t b = 0; b < count; ++b)
        each<R>([&](auto row) KQ_LAMBDA {
            block<W, N>(w[row * width + b], x + b, accum[row]);
#if defined(__GNUC__) && !defined(_MSC_VER)
            // Fold panel reads into the next row's dot instructions instead
            // of caching eight registers per token across both rows.
            if constexpr (row == 0 && R == 2) asm volatile("" ::: "memory");
#endif
        });
    each<R>([&](auto row) KQ_LAMBDA {
        each<N>([&](auto m) KQ_LAMBDA {
            auto& out = y[row * pitch + m];
            const float part = reduce(accum[row][m]);
            out = add ? out + part : part;
        });
    });
}

template<Weight W, int R, int M>
inline void batch(const W* w, std::size_t width, const Panel* x, std::size_t count,
                  float* y, bool add) noexcept {
    if constexpr (M == 1) {
        micro<W, R, 1>(w, width, x, count, y, 1, add);
    } else if constexpr (M == 5) {
        // Verification batch. Ten running sums plus five integer dots would
        // leave just one YMM for unpacking when computing a row pair.
#ifdef __clang__
        constexpr bool split = R == 2 || !std::same_as<W, SB4>;
#else
        constexpr bool split = R == 2;
#endif
        if constexpr (split) {
            micro<W, R, 3>(w, width, x, count, y, 5, add);
            micro<W, R, 2>(w, width, x + 3 * slice_blocks, count, y + 3, 5, add);
        } else {
            micro<W, R, 5>(w, width, x, count, y, 5, add);
        }
    } else {
        constexpr int capacity = R == 1 ? 4 : 3;
        constexpr int parts = (M + capacity - 1) / capacity;
        each<parts>([&](auto i) KQ_LAMBDA {
            constexpr int start = M * i / parts;
            constexpr int n = M * (i + 1) / parts - start;
            micro<W, R, n>(w, width, x + start * slice_blocks, count, y + start, M, add);
        });
    }
}

template<Weight W, int M>
void process(const Job& job, std::size_t begin, std::size_t end) noexcept {
    const auto* weights = static_cast<const W*>(job.weights);
    const auto width = job.shape.columns / 256;
    Panel panels[M * slice_blocks];
    for (std::size_t first = 0; first < width; first += slice_blocks) {
        const auto count = std::min(slice_blocks, width - first);
        for (int m = 0; m < M; ++m)
            for (std::size_t b = 0; b < count; ++b)
                prepare(job.input + 8 * (m * width + first + b), panels[m * slice_blocks + b]);
        auto row = begin;
        for (; row + 1 < end; row += 2)
            batch<W, 2, M>(weights + row * width + first, width, panels, count, job.output + row * M, first != 0);
        if (row < end)
            batch<W, 1, M>(weights + row * width + first, width, panels, count, job.output + row * M, first != 0);
    }
}

} // namespace

template<Weight W>
void KQUANT_ENTRY(const Job& job, std::size_t begin, std::size_t end) noexcept {
    static constexpr Kernel batches[]{
        process<W, 1>, process<W, 2>, process<W, 3>, process<W, 4>,
        process<W, 5>, process<W, 6>, process<W, 7>, process<W, 8>};
    batches[job.shape.tokens - 1](job, begin, end);
}

template void KQUANT_ENTRY<SB4>(const Job&, std::size_t, std::size_t) noexcept;
template void KQUANT_ENTRY<SB5>(const Job&, std::size_t, std::size_t) noexcept;
template void KQUANT_ENTRY<SB6>(const Job&, std::size_t, std::size_t) noexcept;
} // namespace kquant::detail
#undef KQUANT_ENTRY
#undef KQ_INLINE
#undef KQ_NOINLINE
#undef KQ_LAMBDA
