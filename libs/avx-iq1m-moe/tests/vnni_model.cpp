// SPDX-License-Identifier: MIT
#include "../src/simd.hpp"

namespace avx_iq1m::detail {
namespace {

// Exercise the VNNI pre-scaling and reduction on AVX2 hosts. Model only
// VPDPBUSD in scalar C++, including unsigned times signed interpretation.
struct DotModel : VnniWeights {
    static __m256i add(__m256i sum, __m256i u, __m256i q, __m256i) noexcept {
        const auto weights = std::bit_cast<std::array<std::uint8_t, 32>>(u);
        const auto values = std::bit_cast<std::array<std::int8_t, 32>>(q);
        auto lanes = std::bit_cast<std::array<std::int32_t, 8>>(sum);
        for (unsigned i = 0; i < 32; ++i) lanes[i / 4] += weights[i] * values[i];
        return std::bit_cast<__m256i>(lanes);
    }
};

} // namespace
} // namespace avx_iq1m::detail

void vnni_model(avx_iq1m::MatrixView w, const avx_iq1m::BlockQ8K* x,
                float* y, std::size_t m) noexcept {
    using namespace avx_iq1m::detail;
    dispatch<DotModel>(w, x, y, m);
}
