// SPDX-License-Identifier: MIT
#include <immintrin.h>
#include <array>
#include <bit>
#include <cstdint>
#include <cstring>

// Substitute only VPDPBUSD to test the VNNI kernel on AVX2-only hosts.
static __m256i model_dpbusd(__m256i sum, __m256i u, __m256i s) noexcept {
    auto lanes = std::bit_cast<std::array<std::int32_t, 8>>(sum);
    const auto lhs = std::bit_cast<std::array<std::uint8_t, 32>>(u);
    const auto rhs = std::bit_cast<std::array<std::int8_t, 32>>(s);
    for (std::size_t i = 0; i < 32; ++i) lanes[i / 4] += lhs[i] * rhs[i];
    return std::bit_cast<__m256i>(lanes);
}

#define Q8K_DPBUSD model_dpbusd
#include "../src/simd.h"

bool check_vnni_model(const q8k::BlockQ8K* weights, const q8k::BlockQ8K* inputs) {
    using namespace q8k;
    for (int i = 0; i < 256; ++i)
        for (int j = 0; j < 256; ++j)
            if (detail::integer(weights[i], inputs[j]) != detail::scalar.integer(weights[i], inputs[j]))
                return false;

    for (std::size_t m = 1; m <= 16; ++m) {
        for (std::size_t k = 1; k <= 16; ++k) {
            const MatrixViewQ8K w{weights, 15, k * QK_K, 16}, x{inputs, m, k * QK_K, 16};
            float ref[16 * 16]{}, actual[16 * 16]{};
            detail::scalar.gemm(w, x, ref, 16);
            detail::gemm(w, x, actual, 16);
            if (std::memcmp(ref, actual, sizeof(ref))) return false;
        }
    }
    return true;
}
