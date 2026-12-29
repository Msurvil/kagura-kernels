#include "search.hpp"

#include <immintrin.h>

namespace iq::detail {
namespace {

// One group scores four supports. Each selector copies the two 32-bit halves
// of a double together, choosing one of {0, a, b, a+b} for each support.
struct alignas(32) selectors {
    int pair[4][8];
};

template<format F>
inline constexpr auto shuffles = [] {
    std::array<selectors, masks<F>.size() / 4> table{};
    for (unsigned i = 0; i < masks<F>.size(); ++i) {
        for (unsigned p = 0; p < 4; ++p) {
            const int source = (masks<F>[i] >> (2 * p)) & 3;
            auto& row = table[i / 4].pair[p];
            row[2 * (i % 4)] = 2 * source;
            row[2 * (i % 4) + 1] = 2 * source + 1;
        }
    }
    return table;
}();

inline __m256d lookup(__m256d sums, const int* indices) noexcept {
    const auto keys = _mm256_load_si256(reinterpret_cast<const __m256i*>(indices));
    return _mm256_castsi256_pd(_mm256_permutevar8x32_epi32(_mm256_castpd_si256(sums), keys));
}

inline __m256d pair_sums(const double* x) noexcept {
    return _mm256_setr_pd(0, x[0], x[1], x[0] + x[1]);
}

inline __m256d horizontal_min(__m256d x) noexcept {
    const auto halves = _mm256_min_pd(x, _mm256_permute2f128_pd(x, x, 1));
    return _mm256_min_pd(halves, _mm256_permute_pd(halves, 5));
}

} // namespace

template<format F>
unsigned search_avx2(const double* costs) noexcept {
    const auto a = pair_sums(costs);
    const auto b = pair_sums(costs + 2);
    const auto c = pair_sums(costs + 4);
    const auto d = pair_sums(costs + 6);
    const auto score = [=](const selectors& row) {
        const auto left = _mm256_add_pd(lookup(a, row.pair[0]), lookup(b, row.pair[1]));
        const auto right = _mm256_add_pd(lookup(c, row.pair[2]), lookup(d, row.pair[3]));
        return _mm256_add_pd(left, right);
    };

    auto best = score(shuffles<F>[0]);
    auto indices = _mm256_setr_pd(0, 1, 2, 3);
    auto winners = indices;
    for (unsigned i = 1; i < shuffles<F>.size(); ++i) {
        const auto next = score(shuffles<F>[i]);
        indices = _mm256_add_pd(indices, _mm256_set1_pd(4));
        const auto better = _mm256_cmp_pd(next, best, _CMP_LT_OQ);
        winners = _mm256_blendv_pd(winners, indices, better);
        best = _mm256_min_pd(next, best);
    }

    // A tie can span groups. Minimize the index among all matching lanes.
    const auto match = _mm256_cmp_pd(best, horizontal_min(best), _CMP_EQ_OQ);
    const auto ids = _mm256_blendv_pd(_mm256_set1_pd(64), winners, match);
    return static_cast<unsigned>(_mm_cvttsd_si32(_mm256_castpd256_pd128(horizontal_min(ids))));
}

template unsigned search_avx2<format::ternary>(const double*) noexcept;
template unsigned search_avx2<format::quaternary>(const double*) noexcept;

} // namespace iq::detail
