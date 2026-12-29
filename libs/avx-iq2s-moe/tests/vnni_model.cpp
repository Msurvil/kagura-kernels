// SPDX-License-Identifier: MIT
#include "../src/simd.hpp"

#include <random>
#include <vector>

// Exercise the four-product kernel on AVX2-only hosts. For the IQ2_S range,
// pairwise multiply-adds cannot saturate. Widen and sum pairs to model the
// single non-saturating vpdpbusd operation with a zero accumulator.
bool test_vnni_model() {
    using namespace iq2s;
    std::mt19937 rng(530);
    constexpr std::size_t rows = 32, blocks = 4;
    std::vector<BlockIQ2S> w(rows * blocks);
    for (auto& b : w) {
        b.d = 0x3c00;
        for (auto& v : b.qs) v = static_cast<std::uint8_t>(rng());
        for (auto& v : b.qh) v = static_cast<std::uint8_t>(rng());
        for (auto& v : b.scales) v = static_cast<std::uint8_t>(rng());
    }
    const MatrixView view{std::as_bytes(std::span(w)), rows, blocks * QK_K};
    std::vector<BlockQ8K> x(max_tokens * blocks);
    for (auto& b : x) {
        b.d = 0.125f;
        for (auto& v : b.qs) v = static_cast<std::int8_t>(rng());
    }
    for (std::size_t m = 1; m <= max_tokens; ++m) {
        std::vector<float> actual(rows * m), ref(rows * m);
        if (!gemv(view, m, x, ref, Backend::Scalar)) return false;
        detail::run_batch<4>(view, m, x.data(), actual.data(), [](__m256i u, __m256i s) {
            return _mm256_madd_epi16(_mm256_maddubs_epi16(u, s), _mm256_set1_epi16(1));
        });
        if (ref != actual) return false;
    }
    return true;
}
