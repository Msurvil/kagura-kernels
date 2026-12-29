// SPDX-License-Identifier: MIT
#pragma once

#include "router_fused/router.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <vector>

namespace fixture {
namespace rf = router_fused;

// Small dyadic values make the scalar double-precision dot products exactly
// representable in FP32 regardless of the reduction order.
struct Data {
    std::vector<float> x = std::vector<float>(rf::max_tokens * rf::hidden);
    std::vector<float> current = std::vector<float>(rf::max_experts * rf::hidden);
    std::vector<float> peek = std::vector<float>(rf::max_experts * rf::hidden);
    std::array<float, rf::max_experts> bias{};
    std::array<float, rf::max_experts> peek_bias{};

    void randomize() {
        std::uint32_t state = 42;
        const auto fill = [&state](auto& values, float scale) {
            for (auto& v : values) {
                state = 1664525u * state + 1013904223u;
                v = static_cast<float>(static_cast<int>((state >> 16) % 17u) - 8) * scale;
            }
        };
        fill(x, 1.0f / 32);
        fill(current, 1.0f / 64);
        fill(peek, 1.0f / 64);
        fill(bias, 1.0f / 64);
        fill(peek_bias, 1.0f / 64);
    }

    void tied() {
        std::fill(x.begin(), x.end(), 1.0f);
        for (int id = 0; id < rf::max_experts; ++id) {
            current[id * rf::hidden] = id % 31 == 0 ? 2.0f : -1.0f;
            peek[id * rf::hidden] = id % 32 == 31 ? 3.0f : -1.0f;
        }
    }

    // Start from the zero or tied fixture. Alternating unbiased probabilities
    // of 0.5 and 1.0 all become exactly 0.5 after correction.
    void bias_tied() {
        std::fill(x.begin(), x.end(), 1.0f);
        for (int id = 0; id < rf::max_experts; ++id) {
            current[id * rf::hidden] = id % 2 ? 100.0f : 0.0f;
            peek[id * rf::hidden] = id % 2 ? 0.0f : 100.0f;
            bias[id] = id % 2 ? -0.5f : 0.0f;
            peek_bias[id] = id % 2 ? 0.0f : -0.5f;
        }
    }

    // Exercise rounding in the dot reduction in addition to exact sums.
    void vary_input_scale() {
        for (std::size_t i = 0; i < x.size(); ++i) {
            x[i] *= 0.7f + static_cast<float>(i % 17) * 0.017f;
        }
    }

    rf::Request request(int m, int e, int k, rf::ScoringMode mode) const {
        const bool sigmoid = mode == rf::ScoringMode::SigmoidBias;
        return {x.data(), {current.data(), mode, sigmoid ? bias.data() : nullptr, 1.75f},
                {peek.data(), mode, sigmoid ? peek_bias.data() : nullptr, 0.625f}, m, e, k};
    }
};

}  // namespace fixture
