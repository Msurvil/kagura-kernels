// SPDX-License-Identifier: MIT
#include "kernels.hpp"

namespace shw::detail {
namespace {

float signed_value(float x, const std::uint8_t* signs, std::size_t i) noexcept {
    return ((signs[i / 8] >> (i % 8)) & 1) ? -x : x;
}

struct Scalar {
    static constexpr std::size_t width = 1;
    static float broadcast(float x) noexcept { return x; }
    static float load(const float* p) noexcept { return *p; }
    static float add(float a, float b) noexcept { return a + b; }
    static float sub(float a, float b) noexcept { return a - b; }

    template<bool Final>
    static void store(float* p, float x, float scale) noexcept {
        *p = Final ? x * scale : x;
    }

    template<std::size_t N, bool Rotate, bool Final>
    static void block(const float* input, float* output, const std::uint8_t* signs,
                      float scale) noexcept {
        for (std::size_t i = 0; i < N; i += 2) {
            float a = input[i];
            float b = input[i + 1];
            if constexpr (Rotate) {
                a = signed_value(a, signs, i);
                b = signed_value(b, signs, i + 1);
            }
            output[i] = a + b;
            output[i + 1] = a - b;
        }
        combine<Scalar, Final>(output, N, 2, scale);
    }
};

} // namespace

void scalar_rows(const float* input, float* output, const std::uint8_t* signs,
                 std::size_t rows, std::size_t n, bool normalize) noexcept {
    if (n < 8) {
        const float scale = normalize ? normalization(n) : 1.0f;
        for (std::size_t r = 0; r < rows; ++r) {
            for (std::size_t j = 0; j < n; ++j) {
                output[j] = signs ? signed_value(input[j], signs, j) : input[j];
            }
            if (n > 1) combine<Scalar, true>(output, n, 1, scale);
            input += n;
            output += n;
        }
    } else if (signs) {
        transform<Scalar, true>(input, output, signs, rows, n, true);
    } else {
        transform<Scalar, false>(input, output, nullptr, rows, n, normalize);
    }
}

} // namespace shw::detail
