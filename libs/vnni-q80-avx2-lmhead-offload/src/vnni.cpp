// SPDX-License-Identifier: MIT
#include "simd.hpp"

namespace lmhead::detail {
namespace {

// VPDPBUSD needs an unsigned first operand. Bias x by 128 with XOR,
// reusing -128 * sum(w) over all M states to cancel the bias exactly.
struct VnniDot {
    __m256i weights, correction;

    explicit VnniDot(__m256i w) noexcept : weights(w) {
        const auto z = _mm256_setzero_si256();
        const auto bias = _mm256_dpbusd_avx_epi32(z, _mm256_set1_epi8(-128), w);
        correction = _mm256_sub_epi32(z, bias);
    }

    __m256i operator()(__m256i x) const noexcept {
        const auto biased = _mm256_xor_si256(x, _mm256_set1_epi8(-128));
        return _mm256_dpbusd_avx_epi32(correction, biased, weights);
    }
};
} // namespace

void vnni(const Inputs& in, std::size_t begin, std::size_t end, Partial* out) noexcept {
    project_rows(in, begin, end, out, PackedRow<VnniDot>{});
}
} // namespace lmhead::detail
