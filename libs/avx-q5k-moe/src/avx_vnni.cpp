// SPDX-License-Identifier: MIT
#include "x86_kernel.hpp"

namespace q5k::detail {
namespace {

struct VnniDot {
    __m256i scales;

    VnniDot(short a, short b) noexcept {
        const auto pair = _mm_unpacklo_epi64(_mm_set1_epi16(a), _mm_set1_epi16(b));
        scales = _mm256_broadcastsi128_si256(pair);
    }

    __m256i operator()(__m256i q0, __m256i q1, __m256i x0, __m256i x1) const noexcept {
        const auto zero = _mm256_setzero_si256();
        const auto a = _mm256_dpbusd_avx_epi32(zero, q0, x0);
        const auto b = _mm256_dpbusd_avx_epi32(zero, q1, x1);
        // Four products fit in signed 16 bits. Each 128-bit lane now holds
        // four results from group A followed by four from B.
        return _mm256_madd_epi16(_mm256_packs_epi32(a, b), scales);
    }
};

}  // namespace

void avx_vnni(const MatrixView& w, std::size_t m, const BlockQ8K* input, float* output) noexcept {
    run_batch<VnniDot>(w, m, input, output);
}

}  // namespace q5k::detail
