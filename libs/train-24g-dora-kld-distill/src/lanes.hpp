#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

#ifdef DORA_VECTOR_UNIT
#include <immintrin.h>
#endif

// Private to each translation unit so the portable path never calls code
// compiled with an instruction set that it cannot assume.
namespace dora::detail {
namespace {

static_assert(std::numeric_limits<double>::is_iec559 && sizeof(double) == 8);

inline void store(double* out, double x) { *out = x; }
inline double madd(double a, double b, double c) { return std::fma(a, b, c); }
inline double maximum(double a, double b) { return std::max(a, b); }
inline bool finite_lanes(double x) { return std::isfinite(x); }
inline double positive_or(double test, double yes, double no) { return test > 0.0 ? yes : no; }
inline double floor_lanes(double x) { return std::floor(x); }

// The exponent here is integral and in the normal range.
constexpr double power_two(double exponent) {
    return std::bit_cast<double>(static_cast<std::uint64_t>(exponent + 1023.0) << 52);
}

constexpr double exponent_of(double x) {
    return static_cast<double>(std::bit_cast<std::uint64_t>(x) >> 52) - 1023.0;
}

#ifdef DORA_VECTOR_UNIT

struct Four {
    __m256d v;
    Four(double x) : v(_mm256_set1_pd(x)) {}
    Four(__m256d x) : v(x) {}
    friend Four operator+(Four a, Four b) { return _mm256_add_pd(a.v, b.v); }
    friend Four operator-(Four a, Four b) { return _mm256_sub_pd(a.v, b.v); }
    friend Four operator*(Four a, Four b) { return _mm256_mul_pd(a.v, b.v); }
    friend Four operator/(Four a, Four b) { return _mm256_div_pd(a.v, b.v); }
};

inline void store(double* out, Four x) { _mm256_storeu_pd(out, x.v); }
inline Four madd(Four a, Four b, Four c) { return _mm256_fmadd_pd(a.v, b.v, c.v); }
inline Four maximum(Four a, Four b) { return _mm256_max_pd(a.v, b.v); }
inline bool finite_lanes(Four x) {
    const auto abs_x = _mm256_andnot_pd(_mm256_set1_pd(-0.0), x.v);
    const auto inf = _mm256_set1_pd(std::numeric_limits<double>::infinity());
    return _mm256_movemask_pd(_mm256_cmp_pd(abs_x, inf, _CMP_LT_OQ)) == 15;
}
inline Four positive_or(Four test, Four yes, Four no) {
    const auto mask = _mm256_cmp_pd(test.v, _mm256_setzero_pd(), _CMP_GT_OQ);
    return _mm256_blendv_pd(no.v, yes.v, mask);
}
inline Four floor_lanes(Four x) { return _mm256_floor_pd(x.v); }

inline Four power_two(Four exponent) {
    const auto biased = _mm256_cvttpd_epi32((exponent + 1023.0).v);
    return _mm256_castsi256_pd(_mm256_slli_epi64(_mm256_cvtepi32_epi64(biased), 52));
}

inline Four exponent_of(Four x) {
    const auto fields = _mm256_srli_epi64(_mm256_castpd_si256(x.v), 52);
    const auto packed = _mm256_permutevar8x32_epi32(fields, _mm256_setr_epi32(0, 2, 4, 6, 0, 0, 0, 0));
    return Four(_mm256_cvtepi32_pd(_mm256_castsi256_si128(packed))) - 1023.0;
}
#endif

template<class V>
inline V load(const double* ptr) {
    if constexpr (std::is_same_v<V, double>) return *ptr;
#ifdef DORA_VECTOR_UNIT
    else return _mm256_loadu_pd(ptr);
#endif
}

template<class V, class F>
void transform(std::size_t n, double* out, const double* in, F f) {
    std::size_t i = 0;
    if constexpr (!std::is_same_v<V, double>) {
        for (; i + 4 <= n; i += 4) store(out + i, f(i, load<V>(in + i)));
    }
    for (; i < n; ++i) out[i] = f(i, in[i]);
}

template<class V>
void scale_in_place(std::size_t n, double* x, double factor) {
    transform<V>(n, x, x, [=](std::size_t, auto v) { return v * factor; });
}

// Both paths form the same four partial sums and use the same final tree.
template<class V, class F>
double reduce(std::size_t n, F accumulate) {
    double lane[4]{};
    const auto end = n - n % 4;
    if constexpr (std::is_same_v<V, double>) {
        for (std::size_t i = 0; i < end; i += 4)
            for (std::size_t j = 0; j < 4; ++j)
                lane[j] = accumulate(i + j, lane[j]);
    } else {
        V sum(0.0);
        for (std::size_t i = 0; i < end; i += 4) sum = accumulate(i, sum);
        store(lane, sum);
    }
    double sum = (lane[0] + lane[1]) + (lane[2] + lane[3]);
    for (std::size_t i = end; i < n; ++i) sum = accumulate(i, sum);
    return sum;
}

template<class V>
double largest(std::size_t n, const double* x) {
    double peak = -std::numeric_limits<double>::infinity();
    std::size_t i = 0;
    if constexpr (!std::is_same_v<V, double>) {
        V peaks(peak);
        for (; i + 4 <= n; i += 4) peaks = maximum(peaks, load<V>(x + i));
        double values[4];
        store(values, peaks);
        peak = *std::max_element(values, values + 4);
    }
    for (; i < n; ++i) peak = std::max(peak, x[i]);
    return peak;
}

} // namespace
} // namespace dora::detail
