// SPDX-License-Identifier: MIT
#include "../src/vnni_ops.hpp"

namespace {
// Replace only VPDPBUSD with its arithmetic definition. Exercise the same
// unpacking, scaling, bias correction and reduction on AVX2-only test hosts.
__m256i model_dot(__m256i weights, __m256i activations) noexcept {
    std::uint8_t w[32];
    std::int8_t a[32];
    std::memcpy(w, &weights, sizeof w);
    std::memcpy(a, &activations, sizeof a);
    int lanes[8]{};
    for (int j = 0; j < 32; ++j) lanes[j / 4] += w[j] * a[j];
    __m256i result;
    std::memcpy(&result, lanes, sizeof result);
    return result;
}
} // namespace

void vnni_model(iq4xs::MatrixView w, const iq4xs::BlockQ8K* x, float* y, std::size_t m) noexcept {
    iq4xs::detail::run<iq4xs::detail::VnniOps<model_dot>>(w, x, y, m);
}
