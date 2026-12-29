#include "kernels.hpp"

#include <bit>
#include <cmath>
#include <immintrin.h>
#include <limits>

namespace route_drift::detail {

bool select_avx2(std::span<const float> row, std::size_t limit, Candidates& result) noexcept {
    const auto sign = _mm256_set1_ps(-0.0f);
    const auto largest = _mm256_set1_ps(std::numeric_limits<float>::max());
    std::size_t i = 0;
    for (; row.size() - i >= 8; i += 8) {
        const auto block = _mm256_loadu_ps(row.data() + i);
        const auto finite = _mm256_cmp_ps(_mm256_andnot_ps(sign, block), largest, _CMP_LE_OQ);
        if (_mm256_movemask_ps(finite) != 0xff) {
            return false;
        }
        // The admission threshold can only increase as this block is consumed.
        unsigned mask = 0xff;
        if (result.count == limit) {
            const auto floor = _mm256_set1_ps(result.scores[limit - 1]);
            mask = static_cast<unsigned>(_mm256_movemask_ps(_mm256_cmp_ps(block, floor, _CMP_GT_OQ)));
        }
        while (mask != 0) {
            const std::size_t index = i + static_cast<unsigned>(std::countr_zero(mask));
            result.consider(row[index], static_cast<Expert>(index), limit);
            mask &= mask - 1;
        }
    }
    for (; i < row.size(); ++i) {
        if (!std::isfinite(row[i])) {
            return false;
        }
        result.consider(row[i], static_cast<Expert>(i), limit);
    }
    return true;
}

void match_avx2(std::span<const Expert> a, std::span<const Expert> b, Matches& result) noexcept {
    const auto lanes = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    for (std::size_t base = 0; base < b.size(); base += 8) {
        const auto valid = _mm256_cmpgt_epi32(_mm256_set1_epi32(static_cast<int>(b.size() - base)), lanes);
        const auto ranks = _mm256_maskload_epi32(reinterpret_cast<const int*>(b.data() + base), valid);
        for (std::size_t i = 0; i < a.size(); ++i) {
            const auto id = _mm256_set1_epi32(std::bit_cast<int>(a[i]));
            const auto equal = _mm256_and_si256(_mm256_cmpeq_epi32(id, ranks), valid);
            const auto bits = static_cast<std::uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(equal)));
            if (base == 0) {
                result[i] = bits;
            } else {
                result[i] |= bits << base;
            }
        }
    }
}

} // namespace route_drift::detail
