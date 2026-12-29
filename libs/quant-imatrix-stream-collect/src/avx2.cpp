#include "batch.hpp"

#include <immintrin.h>
#include <type_traits>

namespace imatrix::detail {
namespace {

template<class T>
bool finite_batch(std::span<const T> input) noexcept {
    constexpr auto lanes = 32 / sizeof(T);
    std::size_t i = 0;
    for (; input.size() - i >= lanes; i += lanes) {
        const auto bits = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(input.data() + i));
        __m256i bad;
        if constexpr (std::is_same_v<T, float>) {
            const auto mask = _mm256_set1_epi32(0x7f800000);
            bad = _mm256_cmpeq_epi32(_mm256_and_si256(bits, mask), mask);
        } else {
            const auto mask = _mm256_set1_epi16(0x7f80);
            bad = _mm256_cmpeq_epi16(_mm256_and_si256(bits, mask), mask);
        }
        if (_mm256_movemask_epi8(bad)) return false;
    }
    return finite_tail(input.subspan(i));
}

inline __m256d load_four(const float* p) noexcept {
    return _mm256_cvtps_pd(_mm_loadu_ps(p));
}

inline __m256d load_four(const std::uint16_t* p) noexcept {
    const auto packed = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p));
    const auto bits = _mm_slli_epi32(_mm_cvtepu16_epi32(packed), 16);
    return _mm256_cvtps_pd(_mm_castsi128_ps(bits));
}

inline void exact_four(ExactSum* sums, double* subtotal, __m256d term) noexcept {
    const auto previous = _mm256_loadu_pd(subtotal);
    auto next = _mm256_add_pd(previous, term);
    const auto recovered = _mm256_sub_pd(next, _mm256_max_pd(previous, term));
    const auto lower = _mm256_min_pd(previous, term);
    const auto lost = _mm256_cmp_pd(recovered, lower, _CMP_NEQ_OQ);
    const int mask = _mm256_movemask_pd(lost);
    if (mask) {
        for (int lane = 0; lane < 4; ++lane)
            if (mask & (1 << lane)) sums[lane].add(subtotal[lane]);
        next = _mm256_blendv_pd(next, term, lost);
    }
    _mm256_storeu_pd(subtotal, next);
}

template<class T>
void vector_batch(BatchState s, std::span<const T> input) {
    dispatch<T>(s, finite_batch(input), [&]<bool Exact, bool Variance, bool Peaks>() {
        double count = s.tokens;
        for (std::size_t i = 0; i < input.size(); i += s.width) {
            const double reciprocal = Variance ? 1.0 / ++count : 0;
            std::size_t j = 0;
            for (; s.width - j >= 4; j += 4) {
                const auto x = load_four(input.data() + i + j);
                if constexpr (Exact && std::is_same_v<T, float>) {
                    const auto mask = _mm256_set1_epi64x(std::bit_cast<std::int64_t>(high_mask));
                    const auto square = _mm256_mul_pd(x, x);
                    const auto high = _mm256_and_pd(square, _mm256_castsi256_pd(mask));
                    exact_four(s.exact + j, s.sums + j, high);
                    exact_four(s.exact + j, s.low + j, _mm256_sub_pd(square, high));
                } else if constexpr (Exact) {
                    exact_four(s.exact + j, s.sums + j, _mm256_mul_pd(x, x));
                } else {
                    const auto previous = _mm256_loadu_pd(s.sums + j);
                    _mm256_storeu_pd(s.sums + j, _mm256_fmadd_pd(x, x, previous));
                }
                if constexpr (Variance) {
                    const auto mean = _mm256_loadu_pd(s.means + j);
                    const auto delta = _mm256_sub_pd(x, mean);
                    const auto step = _mm256_mul_pd(delta, _mm256_set1_pd(reciprocal));
                    const auto updated = _mm256_add_pd(mean, step);
                    _mm256_storeu_pd(s.means + j, updated);
                    const auto change = _mm256_mul_pd(delta, _mm256_sub_pd(x, updated));
                    const auto m2 = _mm256_loadu_pd(s.m2 + j);
                    _mm256_storeu_pd(s.m2 + j, _mm256_add_pd(m2, change));
                }
                if constexpr (Peaks) {
                    const auto magnitude = _mm256_andnot_pd(_mm256_set1_pd(-0.0), x);
                    const auto peak = _mm256_loadu_pd(s.peaks + j);
                    _mm256_storeu_pd(s.peaks + j, _mm256_max_pd(peak, magnitude));
                }
            }
            for (; j < s.width; ++j)
                scalar_step<Exact, Variance, Peaks>(s, j, input[i + j], reciprocal);
        }
    });
}

} // namespace

void run_avx2(BatchState s, std::span<const float> input) {
    vector_batch(s, input);
}

void run_avx2(BatchState s, std::span<const std::uint16_t> input) {
    vector_batch(s, input);
}

} // namespace imatrix::detail
