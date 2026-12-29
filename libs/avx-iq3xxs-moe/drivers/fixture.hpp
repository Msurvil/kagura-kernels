// SPDX-License-Identifier: MIT
#pragma once

#include <iq3xxs/iq3xxs.hpp>
#include <cmath>
#include <cstring>
#include <random>
#include <vector>

namespace fixture {
using namespace iq3xxs;

inline std::vector<float> activations(std::size_t n) {
    std::mt19937 gen(421);
    std::vector<float> x(n);
    for (float& v : x)
        v = (static_cast<float>(gen() >> 8) * 0x1p-23f - 1.0f) * 1.73205f;
    return x;
}

// Generate valid packed blocks directly, independent of the offline fitter.
struct Weights {
    std::vector<std::byte> bytes;
    MatrixView view;

    Weights(std::size_t rows, std::size_t cols, unsigned seed, std::size_t padding) {
        const auto tight = cols / QK_K * sizeof(BlockIQ3XXS);
        const auto stride = tight + padding;
        const std::size_t start = padding ? 1 : 0;
        bytes.resize(start + stride * (rows - 1) + tight);
        view = {bytes.data() + start, rows, cols, padding ? stride : 0};
        std::mt19937 gen(seed);
        for (std::size_t r = 0; r < rows; ++r) {
            auto* row = bytes.data() + start + r * stride;
            for (std::size_t b = 0; b < cols / QK_K; ++b) {
                auto* block = row + b * sizeof(BlockIQ3XXS);
                const float scale = (0.75f + static_cast<float>(gen() >> 24) / 512) /
                                    (96 * std::sqrt(static_cast<float>(cols)));
                const auto d = fp32_to_fp16(scale);
                block[0] = static_cast<std::byte>(d & 255);
                block[1] = static_cast<std::byte>(d >> 8);
                for (int i = 0; i < 96; i += 4) {
                    auto bits = static_cast<std::uint32_t>(gen());
                    std::memcpy(block + 2 + i, &bits, 4);
                }
            }
        }
    }
};

struct Expert {
    Weights gate, up, down;
    ExpertView view;

    Expert(std::size_t h, std::size_t i, bool padded)
        : gate(i, h, 17, padded ? 3 : 0), up(i, h, 42, padded ? 7 : 0),
          down(h, i, 53, padded ? 5 : 0),
          view{gate.view.data, up.view.data, down.view.data, h, i,
               gate.view.stride, up.view.stride, down.view.stride} {}
};

inline constexpr Backend backends[]{Backend::Scalar, Backend::AVX2, Backend::AVXVNNI};
inline const char* name(Backend b) {
    switch (b) {
    case Backend::Auto: return "Auto";
    case Backend::Scalar: return "Scalar";
    case Backend::AVX2: return "AVX2";
    case Backend::AVXVNNI: return "AVX-VNNI";
    }
    return "unknown";
}

} // namespace fixture
