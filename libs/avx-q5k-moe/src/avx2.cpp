// SPDX-License-Identifier: MIT
#include "x86_kernel.hpp"

namespace q5k::detail {
namespace {

struct Avx2Dot {
    __m256i s0, s1;

    Avx2Dot(short a, short b) noexcept : s0(_mm256_set1_epi16(a)), s1(_mm256_set1_epi16(b)) {}

    __m256i operator()(__m256i q0, __m256i q1, __m256i x0, __m256i x1) const noexcept {
        // Unsigned 5-bit times signed 8-bit. Two products fit in 16 bits
        // (at most 7936 in magnitude), so maddubs cannot saturate.
        const auto a = _mm256_madd_epi16(_mm256_maddubs_epi16(q0, x0), s0);
        const auto b = _mm256_madd_epi16(_mm256_maddubs_epi16(q1, x1), s1);
        return _mm256_add_epi32(a, b);
    }
};

}  // namespace

void avx2(const MatrixView& w, std::size_t m, const BlockQ8K* input, float* output) noexcept {
    run_batch<Avx2Dot>(w, m, input, output);
}

}  // namespace q5k::detail
