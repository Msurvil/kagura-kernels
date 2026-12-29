#include "detail.hpp"

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

namespace vnni::detail {
namespace {

#if defined(_MSC_VER)
#define VNNI_INLINE __forceinline
#else
#define VNNI_INLINE inline __attribute__((always_inline))
#endif

VNNI_INLINE __m256 load8(const bf16* p) noexcept {
    const __m128i packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(packed), 16));
}

VNNI_INLINE __m256 load8(const float* p) noexcept {
    return _mm256_loadu_ps(p);
}

template<class T>
VNNI_INLINE __m256 load_tail(const T* p, std::size_t count) noexcept {
    alignas(32) T padded[8]{};
    std::memcpy(padded, p, count * sizeof(T));
    return load8(padded);
}

VNNI_INLINE float horizontal_sum(__m256 a) noexcept {
    const __m128 halves = _mm_add_ps(_mm256_castps256_ps128(a), _mm256_extractf128_ps(a, 1));
    const __m128 pairs = _mm_add_ps(halves, _mm_movehl_ps(halves, halves));
    return _mm_cvtss_f32(_mm_add_ss(pairs, _mm_shuffle_ps(pairs, pairs, 0x55)));
}

// These thresholds flag possible loss of significance. They are applied once
// per output and require no extra arithmetic in the FMA loop.
struct reduction_guard {
    float cancellation;
    float tiny;
};

template<int Chains>
reduction_guard thresholds(std::size_t k) noexcept {
    // Estimate roundoff as a random walk along the longest chain, including
    // the tail and reduction tree. The subnormal threshold uses a linear bound.
    constexpr float ratio = 0.5f * std::numeric_limits<float>::epsilon() / 1e-5f;
    const float depth = static_cast<float>(k / (8 * Chains)) + 9.0f;
    return {(std::min)(0.5f, ratio * std::sqrt(depth)),
            (std::numeric_limits<float>::min)() * (1.0f + ratio * static_cast<float>(k))};
}

// A second pass over a cancellation-prone row can usually reuse cached inputs.
// Each eight-element chunk splits into two independent binary64 FMA chains.
template<class T>
float retry_double(const bf16* w, const T* x, std::size_t k) noexcept {
    __m256d lo = _mm256_setzero_pd();
    __m256d hi = _mm256_setzero_pd();
    std::size_t i = 0;
    for (; k - i >= 8; i += 8) {
        const __m256 a = load8(w + i);
        const __m256 b = load8(x + i);
        lo = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm256_castps256_ps128(a)),
                             _mm256_cvtps_pd(_mm256_castps256_ps128(b)), lo);
        hi = _mm256_fmadd_pd(_mm256_cvtps_pd(_mm256_extractf128_ps(a, 1)),
                             _mm256_cvtps_pd(_mm256_extractf128_ps(b, 1)), hi);
    }
    const __m256d sums = _mm256_add_pd(lo, hi);
    const __m128d pair = _mm_add_pd(_mm256_castpd256_pd128(sums), _mm256_extractf128_pd(sums, 1));
    double total = _mm_cvtsd_f64(_mm_add_sd(pair, _mm_unpackhi_pd(pair, pair)));
    for (; i < k; ++i) {
        total += static_cast<double>(w[i].to_float()) * widen(x[i]);
    }
    return static_cast<float>(total);
}

template<class T>
float finish(__m256 lanes, const bf16* w, const T* x, std::size_t k,
             reduction_guard guard) noexcept {
    const float sum = horizontal_sum(lanes);
    const float magnitude = horizontal_sum(_mm256_andnot_ps(_mm256_set1_ps(-0.0f), lanes));
    // FP32 intermediates can overflow even when the final answer is finite.
    if (!std::isfinite(sum) || std::fabs(sum) <= guard.tiny) {
        return static_cast<float>(dot_reference(w, x, k));
    }
    return std::fabs(sum) <= magnitude * guard.cancellation ? retry_double(w, x, k) : sum;
}

template<int Rows, int Unroll, class T>
struct tile {
    static constexpr int chains = Unroll / Rows;
    static_assert(chains == 1 || chains == 2 || chains == 4 || chains == 8);
    __m256 acc[Rows][chains]{};

    template<int Step, bool Partial = false>
    VNNI_INLINE void update(const bf16* w, const T* x, std::size_t stride,
                            std::size_t count = 8) noexcept {
        constexpr int lane = Step % chains;
        const __m256 a = Partial ? load_tail(x, count) : load8(x);
        for (int row = 0; row < Rows; ++row) {
            const auto* p = w + row * stride;
            const __m256 b = Partial ? load_tail(p, count) : load8(p);
            acc[row][lane] = _mm256_fmadd_ps(a, b, acc[row][lane]);
        }
    }

    // Each instantiation has fixed offsets and accumulator indices, including
    // for the shorter groups of whole vectors at the end of an odd-sized row.
    template<int Count, int Step = 0>
    VNNI_INLINE void group(const bf16* w, const T* x, std::size_t stride) noexcept {
        update<Step>(w + 8 * Step, x + 8 * Step, stride);
        if constexpr (Step + 1 < Count) {
            group<Count, Step + 1>(w, x, stride);
        }
    }

    template<int Count>
    VNNI_INLINE void remainder(const bf16* w, const T* x, std::size_t k,
                               std::size_t i) noexcept {
        if constexpr (Count > 0) {
            if (k - i >= 8 * Count) {
                group<Count>(w + i, x + i, k);
                i += 8 * Count;
            }
            remainder<Count / 2>(w, x, k, i);
        } else if (i != k) {
            update<0, true>(w + i, x + i, k, k - i);
        }
    }

    VNNI_INLINE __m256 combine(int row) const noexcept {
        const auto& a = acc[row];
        if constexpr (chains == 1) {
            return a[0];
        } else if constexpr (chains == 2) {
            return _mm256_add_ps(a[0], a[1]);
        } else {
            __m256 lo = _mm256_add_ps(a[0], a[1]);
            __m256 hi = _mm256_add_ps(a[2], a[3]);
            if constexpr (chains == 8) {
                lo = _mm256_add_ps(lo, _mm256_add_ps(a[4], a[5]));
                hi = _mm256_add_ps(hi, _mm256_add_ps(a[6], a[7]));
            }
            return _mm256_add_ps(lo, hi);
        }
    }
};

template<int Rows, int Unroll, class T>
void microkernel(const bf16* w, const T* x, float* y, std::size_t k,
                 reduction_guard guard) noexcept {
    tile<Rows, Unroll, T> block;
    std::size_t i = 0;
    for (; k - i >= 8 * Unroll; i += 8 * Unroll) {
        block.template group<Unroll>(w + i, x + i, k);
    }
    block.template remainder<Unroll / 2>(w, x, k, i);
    for (int row = 0; row < Rows; ++row) {
        y[row] = finish(block.combine(row), w + row * k, x, k, guard);
    }
}

template<int Rows, int Unroll, class T>
void sweep(shape d, const bf16* w, const T* x, float* y, std::size_t r = 0) noexcept {
    const auto guard = thresholds<Unroll / Rows>(d.k);
    for (; d.rows - r >= Rows; r += Rows) {
        for (std::size_t t = 0; t < d.tokens; ++t) {
            microkernel<Rows, Unroll>(w + r * d.k, x + t * d.k, y + t * d.rows + r, d.k, guard);
        }
    }
    if constexpr (Rows > 1) {
        if (r != d.rows) {
            sweep<Rows / 2, Unroll>(d, w, x, y, r);
        }
    }
}

template<class T>
void dispatch(shape d, const bf16* w, const T* x, float* y, kernel impl) noexcept {
    switch (impl) {
    case kernel::avx2_1acc:     return sweep<1, 1>(d, w, x, y);
    case kernel::unroll2:       return sweep<1, 2>(d, w, x, y);
    case kernel::unroll4:       return sweep<1, 4>(d, w, x, y);
    case kernel::unroll8_2row:  return sweep<2, 8>(d, w, x, y);
    case kernel::unroll8_4row:  return sweep<4, 8>(d, w, x, y);
    default:                    return sweep<1, 8>(d, w, x, y);
    }
}

#undef VNNI_INLINE

} // namespace

void run_avx2(shape d, const bf16* w, const float* x, float* y, kernel impl) noexcept {
    dispatch(d, w, x, y, impl);
}

void run_avx2(shape d, const bf16* w, const bf16* x, float* y, kernel impl) noexcept {
    dispatch(d, w, x, y, impl);
}

} // namespace vnni::detail
