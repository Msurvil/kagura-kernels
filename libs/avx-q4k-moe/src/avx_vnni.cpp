// SPDX-License-Identifier: MIT
#include "simd.hpp"

namespace avx_q4k_moe::detail {
namespace {

struct DotVNNI {
    __m256i scales;
    DotVNNI(short a, short b) noexcept
        : scales(_mm256_setr_epi16(a, a, a, a, b, b, b, b, a, a, a, a, b, b, b, b)) {}

    __m256i operator()(__m256i acc, __m256i lo, __m256i hi, __m256i x, __m256i y) const noexcept {
        const auto zero = _mm256_setzero_si256();
        const auto a = _mm256_dpbusd_avx_epi32(zero, lo, x);
        const auto b = _mm256_dpbusd_avx_epi32(zero, hi, y);
        // Every four-byte dot fits int16 (at most 7680 in magnitude).
        // PACKSSDW concatenates four results from a and b per 128-bit lane.
        return _mm256_dpwssd_avx_epi32(acc, _mm256_packs_epi32(a, b), scales);
    }
};

} // namespace

void avx_vnni(MatrixView weights, std::size_t rows, std::size_t blocks, std::size_t m,
              const BlockQ8K* input, float* output) noexcept {
    run_batch<DotVNNI>(weights, rows, blocks, m, input, output);
}

} // namespace avx_q4k_moe::detail
