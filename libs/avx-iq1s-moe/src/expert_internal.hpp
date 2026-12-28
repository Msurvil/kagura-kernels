// Copyright (c) 2026 Cleanroom Contributors
// SPDX-License-Identifier: MIT
#pragma once

#include "iq1s_moe/moe.hpp"

#include <array>
#include <cmath>

namespace iq1s_moe::detail {

[[nodiscard]] inline float dot_iq1s_scalar(const IQ1SBlock *blocks, std::size_t block_count,
                                           const float *input) noexcept {
    float sum = 0.0F;
    for (std::size_t block_index = 0; block_index < block_count; ++block_index) {
        const IQ1SBlock &block = blocks[block_index];
        const float super_scale = fp16_to_fp32(block.d);
        for (std::size_t group = 0; group < kGroupsPerBlock; ++group) {
            const std::size_t sub_block = group / 4U;
            const float scale = super_scale * block_group_scale(block, sub_block);
            const float delta = block_group_delta(block, sub_block);
            const auto &grid = kStandardGrid[grid_index(block, group)];
            const std::size_t offset = block_index * kBlockWeights + group * kGroupWeights;
            for (std::size_t element = 0; element < kGroupWeights; ++element) {
                sum += scale * (static_cast<float>(grid[element]) + delta) * input[offset + element];
            }
        }
    }
    return sum;
}

[[nodiscard]] inline float silu(float value) noexcept {
    return value / (1.0F + std::exp(-value));
}

// A group of token rows sharing one decode of each weight row. The routed
// workspace and the contiguous view supply different sets of row pointers.
struct TokenBatch {
    static constexpr std::size_t limit = 5U;
    SimdPath path;
    std::size_t count;
    std::array<const float *, limit> inputs{};
    std::array<const Int8ActivationBlock *, limit> activations{};
    std::array<float *, limit> outputs{};

    void gate_up(const ExpertView &expert, std::size_t begin, std::size_t end) const noexcept;
    void down(const ExpertView &expert, std::size_t begin, std::size_t end) const noexcept;

private:
    void dot(const IQ1SBlock *blocks, std::size_t block_count, float *values) const noexcept;
};

} // namespace iq1s_moe::detail
