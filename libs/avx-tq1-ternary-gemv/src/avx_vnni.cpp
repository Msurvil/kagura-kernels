// SPDX-License-Identifier: MIT
#include "simd.hpp"

namespace tq1::detail {
namespace {
struct AVXVNNI {
    static simd::Decoded decode(const BlockTQ1& w) noexcept { return simd::decode(w); }

    static int dot(const simd::Decoded& w, const std::int8_t* x) noexcept {
        auto sums = _mm256_setzero_si256();
        for (int i = 0; i < 8; ++i) {
            const auto a = simd::load(x + 32 * i);
            // VPDPBUSD takes unsigned magnitudes (including 128) and signed
            // coefficients. Transfer the activation sign to the trit.
            const auto trit = _mm256_sign_epi8(w.lanes[i], a);
            sums = _mm256_dpbusd_avx_epi32(sums, _mm256_abs_epi8(a), trit);
        }
        return simd::reduce(sums);
    }
};
}  // namespace

void avx_vnni(const BlockTQ1* w, const BlockQ8* x, float* y, std::size_t m,
              std::size_t n, std::size_t blocks) noexcept {
    run<AVXVNNI>(w, x, y, m, n, blocks);
}
}  // namespace tq1::detail
