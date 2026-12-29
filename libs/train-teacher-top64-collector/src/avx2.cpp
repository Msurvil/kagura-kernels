#include "select.hpp"

#include <bit>
#include <immintrin.h>

namespace tk64::detail {

bool scan_avx2(Heap& heap, std::span<const float> input, bool weights) noexcept {
    const auto inf = _mm256_set1_ps(infinity);
    auto threshold = _mm256_set1_ps(heap.nodes[0].score);
    std::size_t i = k;
    for (; i <= input.size() - 8; i += 8) {
        const auto scores = _mm256_loadu_ps(input.data() + i);
        auto invalid = _mm256_cmp_ps(scores, inf, _CMP_NLT_UQ);
        if (weights) {
            invalid = _mm256_or_ps(invalid,
                _mm256_cmp_ps(scores, _mm256_setzero_ps(), _CMP_LT_OQ));
        }
        if (_mm256_movemask_ps(invalid)) return false;
        unsigned candidates = static_cast<unsigned>(
            _mm256_movemask_ps(_mm256_cmp_ps(scores, threshold, _CMP_GT_OQ)));
        if (candidates == 0) continue;
        do {
            const auto id = i + static_cast<unsigned>(std::countr_zero(candidates));
            heap.offer(input[id], id);
            candidates &= candidates - 1;
        } while (candidates);
        threshold = _mm256_set1_ps(heap.nodes[0].score);
    }
    return scan_scalar(heap, input, i, weights);
}

} // namespace tk64::detail
