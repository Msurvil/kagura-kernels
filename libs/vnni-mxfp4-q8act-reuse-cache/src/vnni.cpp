// SPDX-License-Identifier: MIT
#include "simd.hpp"

namespace mxfp4::detail {
namespace {

struct Vnni : BiasedE2M1 {
    static std::int32_t dot(__m256i codes, const BlockQ8_32& a) noexcept {
        const auto partial = _mm256_dpbusd_avx_epi32(_mm256_setzero_si256(), codes, load(a));
        return correct(partial, a);
    }
};

}  // namespace

void apply_vnni(const BlockQ8_32* cache, std::size_t tokens, std::size_t pitch,
                const BlockMXFP4* weights, std::size_t rows, float* output) noexcept {
    apply_rows<Vnni>(cache, tokens, pitch, weights, rows, output);
}

}  // namespace mxfp4::detail
