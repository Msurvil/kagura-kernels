// Copyright (c) 2026 Cleanroom Contributors
// SPDX-License-Identifier: MIT
#include "iq1s_moe/iq1s.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>

namespace iq1s_moe {
namespace {

[[nodiscard]] constexpr std::uint32_t bitcast_u32(float value) noexcept {
    return std::bit_cast<std::uint32_t>(value);
}
[[nodiscard]] constexpr float bitcast_f32(std::uint32_t value) noexcept {
    return std::bit_cast<float>(value);
}

[[nodiscard]] const std::array<std::uint16_t, 6561> & ternary_grid_map() noexcept {
    static const std::array<std::uint16_t, 6561> map = [] {
        std::array<std::uint16_t, 6561> result{};
        for (std::size_t code = 0; code < result.size(); ++code) {
            std::array<std::int8_t, kGroupWeights> desired{};
            std::size_t remainder = code;
            for (std::size_t element = 0; element < kGroupWeights; ++element) {
                desired[element] = static_cast<std::int8_t>(static_cast<int>(remainder % 3U) - 1);
                remainder /= 3U;
            }
            std::size_t best = 0;
            int best_distance = std::numeric_limits<int>::max();
            for (std::size_t candidate = 0; candidate < kGridEntries; ++candidate) {
                int distance = 0;
                for (std::size_t element = 0; element < kGroupWeights; ++element) {
                    const int difference = static_cast<int>(desired[element]) -
                                           static_cast<int>(kStandardGrid[candidate][element]);
                    distance += difference * difference;
                }
                if (distance < best_distance) {
                    best_distance = distance;
                    best = candidate;
                }
            }
            result[code] = static_cast<std::uint16_t>(best);
        }
        return result;
    }();
    return map;
}

[[nodiscard]] std::size_t ternary_code(const std::array<std::int8_t, kGroupWeights> & values) noexcept {
    std::size_t code = 0;
    std::size_t place = 1;
    for (const std::int8_t value : values) {
        const int digit = std::clamp(static_cast<int>(value) + 1, 0, 2);
        code += static_cast<std::size_t>(digit) * place;
        place *= 3U;
    }
    return code;
}

[[nodiscard]] int nearest_ternary(float value) noexcept {
    if (value < -0.5F) {
        return -1;
    }
    if (value > 0.5F) {
        return 1;
    }
    return 0;
}

} // namespace

float fp16_to_fp32(std::uint16_t bits) noexcept {
    const std::uint32_t sign = (static_cast<std::uint32_t>(bits) & 0x8000U) << 16U;
    const std::uint32_t exponent = (bits >> 10U) & 0x1FU;
    const std::uint32_t mantissa = bits & 0x03FFU;
    if (exponent == 0U) {
        if (mantissa == 0U) {
            return bitcast_f32(sign);
        }
        // Normalize a binary16 subnormal before converting its exponent.
        std::uint32_t normalized = mantissa;
        std::uint32_t shift = 0;
        while ((normalized & 0x0400U) == 0U) {
            normalized <<= 1U;
            ++shift;
        }
        const std::uint32_t exp32 = 127U - 15U - shift + 1U;
        const std::uint32_t mant32 = (normalized & 0x03FFU) << 13U;
        return bitcast_f32(sign | (exp32 << 23U) | mant32);
    }
    if (exponent == 0x1FU) {
        return bitcast_f32(sign | 0x7F800000U | (mantissa << 13U));
    }
    const std::uint32_t exp32 = exponent + (127U - 15U);
    return bitcast_f32(sign | (exp32 << 23U) | (mantissa << 13U));
}

std::uint16_t fp32_to_fp16(float value) noexcept {
    const std::uint32_t bits = bitcast_u32(value);
    const std::uint32_t sign = (bits >> 16U) & 0x8000U;
    const std::uint32_t exponent = (bits >> 23U) & 0xFFU;
    const std::uint32_t mantissa = bits & 0x007FFFFFU;
    if (exponent == 0xFFU) {
        if (mantissa == 0U) return static_cast<std::uint16_t>(sign | 0x7C00U);
        const std::uint16_t payload = static_cast<std::uint16_t>(mantissa >> 13U);
        return static_cast<std::uint16_t>(sign | 0x7C00U | (payload != 0U ? payload : 1U));
    }
    const int unbiased = static_cast<int>(exponent) - 127;
    if (unbiased > 15) {
        return static_cast<std::uint16_t>(sign | 0x7C00U);
    }
    if (unbiased >= -14) {
        std::uint32_t rounded = mantissa + 0x00000FFFU + ((mantissa >> 13U) & 1U);
        std::uint32_t half_exponent = static_cast<std::uint32_t>(unbiased + 15);
        if (rounded > 0x007FFFFFU) {
            rounded = 0U;
            ++half_exponent;
            if (half_exponent >= 31U) {
                return static_cast<std::uint16_t>(sign | 0x7C00U);
            }
        }
        return static_cast<std::uint16_t>(sign | (half_exponent << 10U) | (rounded >> 13U));
    }
    if (unbiased < -25) {
        return static_cast<std::uint16_t>(sign);
    }
    const unsigned shift = static_cast<unsigned>(126 - static_cast<int>(exponent));
    const std::uint32_t significand = mantissa | 0x00800000U;
    const std::uint32_t rounding = (1U << (shift - 1U)) - 1U +
                                   ((significand >> shift) & 1U);
    const std::uint32_t rounded = (significand + rounding) >> shift;
    return static_cast<std::uint16_t>(sign | rounded);
}

std::uint16_t fp32_to_bf16(float value) noexcept {
    const std::uint32_t bits = bitcast_u32(value);
    const std::uint32_t rounding = 0x7FFFU + ((bits >> 16U) & 1U);
    return static_cast<std::uint16_t>((bits + rounding) >> 16U);
}

void dequantize_iq1s_block(const IQ1SBlock &block,
                           std::span<float, kBlockWeights> output) noexcept {
    const float super_scale = fp16_to_fp32(block.d);
    for (std::size_t group = 0; group < kGroupsPerBlock; ++group) {
        const std::size_t sub_block = group / 4U;
        const float scale = super_scale * block_group_scale(block, sub_block);
        const float delta = block_group_delta(block, sub_block);
        const auto &grid = kStandardGrid[grid_index(block, group)];
        const std::size_t offset = group * kGroupWeights;
        for (std::size_t element = 0; element < kGroupWeights; ++element) {
            output[offset + element] = scale * (static_cast<float>(grid[element]) + delta);
        }
    }
}

void dequantize_iq1s(std::span<const IQ1SBlock> blocks,
                    std::span<float> output) noexcept {
    if (output.size() < blocks.size() * kBlockWeights) {
        return;
    }
    for (std::size_t index = 0; index < blocks.size(); ++index) {
        auto destination = std::span<float, kBlockWeights>(output.data() + index * kBlockWeights,
                                                            kBlockWeights);
        dequantize_iq1s_block(blocks[index], destination);
    }
}

void quantize_iq1s(std::span<const float> input,
                   std::span<IQ1SBlock> output) noexcept {
    const std::size_t block_count = input.size() / kBlockWeights;
    if (input.size() % kBlockWeights != 0U || output.size() < block_count) {
        return;
    }
    const auto &map = ternary_grid_map();
    for (std::size_t block_index = 0; block_index < block_count; ++block_index) {
        IQ1SBlock &block = output[block_index];
        block = IQ1SBlock{};
        const float *source = input.data() + block_index * kBlockWeights;
        float maximum = 0.0F;
        for (std::size_t element = 0; element < kBlockWeights; ++element) {
            maximum = std::max(maximum, std::fabs(source[element]));
        }
        if (maximum == 0.0F) {
            continue;
        }
        float super_scale = maximum / (15.0F * 1.125F);
        block.d = fp32_to_fp16(super_scale);
        super_scale = fp16_to_fp32(block.d);
        if (super_scale == 0.0F) {
            continue;
        }
        for (std::size_t sub_block = 0; sub_block < kBlockWeights / 32U; ++sub_block) {
            float best_error = std::numeric_limits<float>::infinity();
            std::array<std::size_t, 4> best_grids{};
            int best_multiplier = 1;
            bool best_negative_delta = false;
            for (int multiplier = 1; multiplier <= 15; multiplier += 2) {
                for (const bool negative_delta : {false, true}) {
                    const float delta = negative_delta ? -kIq1sDelta : kIq1sDelta;
                    const float inverse = 1.0F / (super_scale * static_cast<float>(multiplier));
                    float total_error = 0.0F;
                    std::array<std::size_t, 4> candidate_grids{};
                    const float scale = super_scale * static_cast<float>(multiplier);
                    for (std::size_t within = 0; within < 4U; ++within) {
                        const std::size_t group = sub_block * 4U + within;
                        std::array<std::int8_t, kGroupWeights> desired{};
                        for (std::size_t element = 0; element < kGroupWeights; ++element) {
                            const float normalized = source[group * kGroupWeights + element] * inverse - delta;
                            desired[element] = static_cast<std::int8_t>(nearest_ternary(normalized));
                        }
                        const std::size_t candidate = map[ternary_code(desired)];
                        candidate_grids[within] = candidate;
                        const auto &grid = kStandardGrid[candidate];
                        for (std::size_t element = 0; element < kGroupWeights; ++element) {
                            const float estimate = scale * (static_cast<float>(grid[element]) + delta);
                            const float difference = source[group * kGroupWeights + element] - estimate;
                            total_error += difference * difference;
                        }
                    }
                    if (total_error < best_error) {
                        best_error = total_error;
                        best_grids = candidate_grids;
                        best_multiplier = multiplier;
                        best_negative_delta = negative_delta;
                    }
                }
            }
            const auto selector = static_cast<unsigned>((best_multiplier - 1) / 2);
            block.qh[sub_block] = static_cast<std::uint16_t>(
                (selector << 12U) | (best_negative_delta ? 0x8000U : 0U));
            for (std::size_t within = 0; within < 4U; ++within) {
                const std::size_t group = sub_block * 4U + within;
                const std::size_t best_grid = best_grids[within];
                block.qs[group] = static_cast<std::uint8_t>(best_grid & 0xFFU);
                block.qh[sub_block] = static_cast<std::uint16_t>(
                    block.qh[sub_block] |
                    static_cast<std::uint16_t>(((best_grid >> 8U) & 7U) << (3U * within)));
            }
        }
    }
}

std::vector<IQ1SBlock> quantize_iq1s(std::span<const float> input) {
    std::vector<IQ1SBlock> result((input.size() + kBlockWeights - 1U) / kBlockWeights);
    if (input.size() % kBlockWeights != 0U) {
        result.clear();
        return result;
    }
    quantize_iq1s(input, result);
    return result;
}

} // namespace iq1s_moe
