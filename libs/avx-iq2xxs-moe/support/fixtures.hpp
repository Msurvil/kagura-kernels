// SPDX-License-Identifier: MIT
#pragma once

#include <iq2xxs/iq2xxs.hpp>

#include <random>
#include <vector>

namespace fixtures {
using namespace iq2xxs;

struct Matrix {
    std::size_t rows, cols, stride;
    std::vector<BlockIQ2XXS> blocks;

    Matrix(std::size_t r, std::size_t c, std::mt19937& rng, std::size_t pad = 0)
        : rows(r), cols(c), stride(c / QK + pad), blocks(r * stride) {
        // Every 64-bit payload is valid. Sample the full range of both tables
        // and all 16 scales without invoking the offline weight optimizer.
        for (std::size_t row = 0; row < rows; ++row) {
            for (std::size_t b = 0; b < stride; ++b) {
                auto& block = blocks[row * stride + b];
                block.d = b < cols / QK ? static_cast<std::uint16_t>(0x0c00 + rng() % 2048)
                                        : 0x7e00; // poison padding
                for (auto& q : block.qs) q = static_cast<std::uint16_t>(rng());
            }
        }
    }

    MatrixView view() const { return {blocks, rows, cols, stride}; }
};

inline std::vector<float> activations(std::size_t n, std::mt19937& rng) {
    std::vector<float> x(n);
    for (auto& v : x) v = static_cast<float>(rng() >> 8) * 0x1p-23f - 1.0f;
    return x;
}
} // namespace fixtures
