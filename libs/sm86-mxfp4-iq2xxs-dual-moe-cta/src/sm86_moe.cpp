// Copyright (c) 2026 Open Source Contributors
// SPDX-License-Identifier: MIT
#include "sm86_mxfp4_iq2xxs_dual_moe_cta.hpp"
#include "iq2_tables.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

namespace sm86_moe {
namespace {

constexpr std::uint16_t float_to_half(float value) noexcept {
    const std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
    const std::uint32_t sign = (bits >> 16U) & 0x8000U;
    const std::uint32_t exponent = (bits >> 23U) & 0xffU;
    const std::uint32_t mantissa = bits & 0x7fffffU;
    if (exponent == 0xffU) {
        return static_cast<std::uint16_t>(sign | 0x7c00U | (mantissa != 0U ? 0x0200U : 0U));
    }
    const int half_exponent = static_cast<int>(exponent) - 127 + 15;
    if (half_exponent >= 31) {
        return static_cast<std::uint16_t>(sign | 0x7c00U);
    }
    if (half_exponent <= 0) {
        if (half_exponent < -10) {
            return static_cast<std::uint16_t>(sign);
        }
        const std::uint32_t rounded = (mantissa | 0x800000U) >> static_cast<unsigned>(14 - half_exponent);
        return static_cast<std::uint16_t>(sign | rounded);
    }
    std::uint32_t rounded_mantissa = mantissa + 0x1000U;
    int adjusted_exponent = half_exponent;
    if (rounded_mantissa >= 0x800000U) {
        rounded_mantissa = 0U;
        ++adjusted_exponent;
    }
    if (adjusted_exponent >= 31) {
        return static_cast<std::uint16_t>(sign | 0x7c00U);
    }
    return static_cast<std::uint16_t>(sign |
                                      (static_cast<std::uint32_t>(adjusted_exponent) << 10U) |
                                      (rounded_mantissa >> 13U));
}

float half_to_float(std::uint16_t value) noexcept {
    const std::uint32_t sign = static_cast<std::uint32_t>(value & 0x8000U) << 16U;
    std::uint32_t exponent = (value >> 10U) & 0x1fU;
    std::uint32_t mantissa = value & 0x3ffU;
    if (exponent == 0U) {
        if (mantissa == 0U) {
            return std::bit_cast<float>(sign);
        }
        int shift = 0;
        while ((mantissa & 0x400U) == 0U) {
            mantissa <<= 1U;
            ++shift;
        }
        mantissa &= 0x3ffU;
        exponent = static_cast<std::uint32_t>(127 - 15 - shift + 1);
    } else if (exponent == 0x1fU) {
        exponent = 0xffU;
    } else {
        exponent += 127U - 15U;
    }
    return std::bit_cast<float>(sign | (exponent << 23U) | (mantissa << 13U));
}

float mxfp4_scale(const std::uint8_t exponent) noexcept {
    return std::ldexp(1.0F, static_cast<int>(exponent) - 127);
}

std::uint8_t nearest_mxfp4_code(float normalized) noexcept {
    const bool negative = normalized < 0.0F;
    const float magnitude = std::fabs(normalized);
    std::uint8_t best = 0U;
    float best_error = std::numeric_limits<float>::infinity();
    for (std::uint8_t code = 0U; code < 8U; ++code) {
        const float error = std::fabs(magnitude - mxfp4_value(code));
        if (error < best_error) {
            best_error = error;
            best = code;
        }
    }
    return static_cast<std::uint8_t>(negative ? best | 0x08U : best);
}

bool multiplication_fits(std::size_t lhs, std::size_t rhs) noexcept {
    return rhs == 0U || lhs <= std::numeric_limits<std::size_t>::max() / rhs;
}

Status validate_shape(int M, int H, int I) noexcept {
    if (M < 1 || M > kMaxBatch) {
        return Status::invalid_batch;
    }
    if (H < 1 || I < 1) {
        return Status::invalid_dimensions;
    }
    if (!multiplication_fits(static_cast<std::size_t>(M), static_cast<std::size_t>(H)) ||
        !multiplication_fits(static_cast<std::size_t>(M), static_cast<std::size_t>(I))) {
        return Status::invalid_dimensions;
    }
    if (mxfp4_row_bytes(H) == 0U || iq2xxs_row_bytes(H) == 0U ||
        mxfp4_storage_bytes(H, I) == 0U || iq2xxs_storage_bytes(H, I) == 0U) {
        return Status::invalid_dimensions;
    }
    return Status::ok;
}

}  // namespace

float decode_mxfp4_weight(const std::uint8_t* block, int index) noexcept {
    if (block == nullptr || index < 0 || index >= kMxfp4BlockWeights) {
        return 0.0F;
    }
    const std::uint8_t packed = block[1 + index / 2];
    const std::uint8_t code = static_cast<std::uint8_t>((index & 1) == 0 ? packed & 0x0fU
                                                                            : packed >> 4U);
    return mxfp4_scale(block[0]) * mxfp4_value(code);
}

float decode_iq2xxs_weight(const std::uint8_t* block, int index) noexcept {
    if (block == nullptr || index < 0 || index >= kIq2xxsBlockWeights) {
        return 0.0F;
    }
    const std::uint16_t d_bits = static_cast<std::uint16_t>(block[0]) |
                                 (static_cast<std::uint16_t>(block[1]) << 8U);
    const int group = index / 32;
    const int lane = index % 32;
    const int sub_group = lane / 8;
    const int sub_index = lane % 8;
    const std::size_t word_offset = 2U + static_cast<std::size_t>(group * 4) * 2U;
    const std::uint32_t low = static_cast<std::uint32_t>(block[word_offset]) |
                              (static_cast<std::uint32_t>(block[word_offset + 1U]) << 8U) |
                              (static_cast<std::uint32_t>(block[word_offset + 2U]) << 16U) |
                              (static_cast<std::uint32_t>(block[word_offset + 3U]) << 24U);
    const std::uint32_t high = static_cast<std::uint32_t>(block[word_offset + 4U]) |
                               (static_cast<std::uint32_t>(block[word_offset + 5U]) << 8U) |
                               (static_cast<std::uint32_t>(block[word_offset + 6U]) << 16U) |
                               (static_cast<std::uint32_t>(block[word_offset + 7U]) << 24U);
    const std::uint8_t grid_index = static_cast<std::uint8_t>((low >> (8U * static_cast<unsigned>(sub_group))) & 0xffU);
    const std::uint8_t sign_index = static_cast<std::uint8_t>((high >> (7U * static_cast<unsigned>(sub_group))) & 0x7fU);
    const std::uint8_t grid_byte = static_cast<std::uint8_t>(
        (iq2_tables::grid[grid_index] >> (8U * static_cast<unsigned>(sub_index))) & 0xffU);
    const float d = half_to_float(d_bits);
    const float db = d * (0.5F + static_cast<float>((high >> 28U) & 0x0fU)) * 0.25F;
    const float sign = (iq2_tables::signs[sign_index] & static_cast<std::uint8_t>(1U << sub_index)) != 0U
                           ? -1.0F
                           : 1.0F;
    return db * static_cast<float>(grid_byte) * sign;
}

Status encode_mxfp4(std::span<const float> values, int hidden_size, int intermediate_size,
                    std::span<std::uint8_t> destination) noexcept {
    if (hidden_size < 1 || intermediate_size < 1 ||
        !multiplication_fits(static_cast<std::size_t>(hidden_size), static_cast<std::size_t>(intermediate_size))) {
        return Status::invalid_dimensions;
    }
    const std::size_t element_count = static_cast<std::size_t>(hidden_size) *
                                      static_cast<std::size_t>(intermediate_size);
    const std::size_t required = mxfp4_storage_bytes(hidden_size, intermediate_size);
    if (required == 0U || values.size() < element_count || destination.size() < required) {
        return Status::insufficient_weight_bytes;
    }
    const std::size_t row_bytes = mxfp4_row_bytes(hidden_size);
    const int block_count = (hidden_size + kMxfp4BlockWeights - 1) / kMxfp4BlockWeights;
    for (int row = 0; row < intermediate_size; ++row) {
        std::uint8_t* row_destination = destination.data() + static_cast<std::size_t>(row) * row_bytes;
        const float* row_values = values.data() + static_cast<std::size_t>(row) * hidden_size;
        for (int block_index = 0; block_index < block_count; ++block_index) {
            const int first = block_index * kMxfp4BlockWeights;
            const int count = std::min(kMxfp4BlockWeights, hidden_size - first);
            float maximum = 0.0F;
            for (int j = 0; j < count; ++j) {
                maximum = std::max(maximum, std::fabs(row_values[first + j]));
            }
            std::uint8_t exponent = 0U;
            float scale = 0.0F;
            if (maximum > 0.0F && std::isfinite(maximum)) {
                const float target = maximum / 6.0F;
                int power = target > 0.0F
                                ? static_cast<int>(std::floor(std::log2(target) + 0.5F))
                                : -127;
                power = std::clamp(power, -127, 127);
                exponent = static_cast<std::uint8_t>(power + 127);
                scale = std::ldexp(1.0F, power);
            }
            std::uint8_t* block = row_destination + static_cast<std::size_t>(block_index) * kMxfp4BlockBytes;
            block[0] = exponent;
            std::memset(block + 1, 0, kMxfp4BlockBytes - 1U);
            for (int j = 0; j < count; ++j) {
                const std::uint8_t code = scale == 0.0F ? 0U : nearest_mxfp4_code(row_values[first + j] / scale);
                std::uint8_t& packed = block[1 + j / 2];
                if ((j & 1) == 0) {
                    packed = static_cast<std::uint8_t>((packed & 0xf0U) | code);
                } else {
                    packed = static_cast<std::uint8_t>((packed & 0x0fU) | (code << 4U));
                }
            }
        }
    }
    return Status::ok;
}

Status encode_iq2xxs(std::span<const float> values, int hidden_size, int intermediate_size,
                     std::span<std::uint8_t> destination) noexcept {
    if (hidden_size < 1 || intermediate_size < 1 ||
        !multiplication_fits(static_cast<std::size_t>(hidden_size), static_cast<std::size_t>(intermediate_size))) {
        return Status::invalid_dimensions;
    }
    const std::size_t element_count = static_cast<std::size_t>(hidden_size) *
                                      static_cast<std::size_t>(intermediate_size);
    const std::size_t required = iq2xxs_storage_bytes(hidden_size, intermediate_size);
    if (required == 0U || values.size() < element_count || destination.size() < required) {
        return Status::insufficient_weight_bytes;
    }
    const std::size_t row_bytes = iq2xxs_row_bytes(hidden_size);
    const int block_count = (hidden_size + kIq2xxsBlockWeights - 1) / kIq2xxsBlockWeights;
    for (int row = 0; row < intermediate_size; ++row) {
        std::uint8_t* row_destination = destination.data() + static_cast<std::size_t>(row) * row_bytes;
        const float* row_values = values.data() + static_cast<std::size_t>(row) * hidden_size;
        for (int block_index = 0; block_index < block_count; ++block_index) {
            const int first = block_index * kIq2xxsBlockWeights;
            const int count = std::min(kIq2xxsBlockWeights, hidden_size - first);
            float maximum = 0.0F;
            for (int j = 0; j < count; ++j) {
                maximum = std::max(maximum, std::fabs(row_values[first + j]));
            }
            const float unquantized_scale = maximum > 0.0F && std::isfinite(maximum)
                                                ? maximum * (8.0F / 43.0F)
                                                : 0.0F;
            const std::uint16_t d_bits = float_to_half(unquantized_scale);
            const float scale = half_to_float(d_bits);
            std::uint8_t* block = row_destination + static_cast<std::size_t>(block_index) * kIq2xxsBlockBytes;
            block[0] = static_cast<std::uint8_t>(d_bits & 0xffU);
            block[1] = static_cast<std::uint8_t>(d_bits >> 8U);
            std::memset(block + 2, 0, kIq2xxsBlockBytes - 2U);
            if (scale != 0.0F) {
                const float db = scale * 0.125F;
                for (int group = 0; group < 8; ++group) {
                    const int group_first = first + group * 32;
                    std::uint32_t low = 0U;
                    std::uint32_t high = 0U;
                    for (int sub_group = 0; sub_group < 4; ++sub_group) {
                        const int subgroup_first = group_first + sub_group * 8;
                        std::uint8_t sign_mask = 0U;
                        float best_error = std::numeric_limits<float>::infinity();
                        std::uint8_t best_grid = 0U;
                        for (std::uint16_t grid_index = 0U; grid_index < 256U; ++grid_index) {
                            float error = 0.0F;
                            for (int lane = 0; lane < 8; ++lane) {
                                const int hidden = subgroup_first + lane;
                                const float value = hidden < first + count ? row_values[hidden] : 0.0F;
                                const float magnitude = static_cast<float>(
                                    (iq2_tables::grid[grid_index] >> (8U * static_cast<unsigned>(lane))) & 0xffU) * db;
                                error += std::fabs(std::fabs(value) - magnitude);
                            }
                            if (error < best_error) {
                                best_error = error;
                                best_grid = static_cast<std::uint8_t>(grid_index);
                            }
                        }
                        for (int lane = 0; lane < 8; ++lane) {
                            const int hidden = subgroup_first + lane;
                            if (hidden < first + count && row_values[hidden] < 0.0F) {
                                sign_mask = static_cast<std::uint8_t>(sign_mask | (1U << lane));
                            }
                        }
                        std::uint8_t sign_index = 0U;
                        while (sign_index < 127U && iq2_tables::signs[sign_index] != sign_mask) ++sign_index;
                        low |= static_cast<std::uint32_t>(best_grid) << (8U * static_cast<unsigned>(sub_group));
                        high |= static_cast<std::uint32_t>(sign_index) <<
                                (7U * static_cast<unsigned>(sub_group));
                    }
                    const std::size_t word_offset = 2U + static_cast<std::size_t>(group * 4) * 2U;
                    block[word_offset] = static_cast<std::uint8_t>(low & 0xffU);
                    block[word_offset + 1U] = static_cast<std::uint8_t>((low >> 8U) & 0xffU);
                    block[word_offset + 2U] = static_cast<std::uint8_t>((low >> 16U) & 0xffU);
                    block[word_offset + 3U] = static_cast<std::uint8_t>((low >> 24U) & 0xffU);
                    block[word_offset + 4U] = static_cast<std::uint8_t>(high & 0xffU);
                    block[word_offset + 5U] = static_cast<std::uint8_t>((high >> 8U) & 0xffU);
                    block[word_offset + 6U] = static_cast<std::uint8_t>((high >> 16U) & 0xffU);
                    block[word_offset + 7U] = static_cast<std::uint8_t>((high >> 24U) & 0xffU);
                }
            }
        }
    }
    return Status::ok;
}

Status validate(const MoeProblem& problem) noexcept {
    const Status shape_status = validate_shape(problem.M, problem.H, problem.I);
    if (shape_status != Status::ok) {
        return shape_status;
    }
    if (problem.N_core < 0 || problem.N_core > problem.expert_count) {
        return Status::invalid_core_count;
    }
    if (problem.activations == nullptr || problem.experts == nullptr || problem.slots == nullptr ||
        problem.output == nullptr) {
        return Status::null_pointer;
    }
    if (problem.expert_count < 1) {
        return Status::invalid_expert;
    }
    const std::size_t mx_row = mxfp4_row_bytes(problem.H);
    const std::size_t iq_row = iq2xxs_row_bytes(problem.H);
    for (int expert = 0; expert < problem.expert_count; ++expert) {
        const std::size_t row_bytes = expert < problem.N_core ? mx_row : iq_row;
        const ExpertWeights& descriptor = problem.experts[expert];
        const std::size_t row_count = static_cast<std::size_t>(problem.I - 1);
        const bool offset_fits = multiplication_fits(descriptor.row_stride, row_count);
        const std::size_t row_offset = offset_fits ? descriptor.row_stride * row_count : 0U;
        if (descriptor.data == nullptr || descriptor.row_stride < row_bytes ||
            !offset_fits || row_offset > std::numeric_limits<std::size_t>::max() - row_bytes ||
            descriptor.bytes < row_offset + row_bytes) {
            return Status::insufficient_weight_bytes;
        }
    }
    for (int row = 0; row < problem.M; ++row) {
        const int slot = problem.slots[row];
        if (slot < 0 || slot >= problem.expert_count) {
            return Status::invalid_expert;
        }
    }
    return Status::ok;
}

Status moe_gemv_cpu(const MoeProblem& problem) noexcept {
    const Status validation = validate(problem);
    if (validation != Status::ok) {
        return validation;
    }
    for (int row = 0; row < problem.M; ++row) {
        const int slot = problem.slots[row];
        const ExpertWeights& expert = problem.experts[slot];
        const bool use_mxfp4 = slot < problem.N_core;
        const float* activation = problem.activations + static_cast<std::size_t>(row) * problem.H;
        float* output = problem.output + static_cast<std::size_t>(row) * problem.I;
        for (int output_index = 0; output_index < problem.I; ++output_index) {
            const std::uint8_t* weights = expert.data +
                                          expert.row_stride * static_cast<std::size_t>(output_index);
            float sum = 0.0F;
            for (int hidden = 0; hidden < problem.H; ++hidden) {
                const float weight = use_mxfp4
                                         ? decode_mxfp4_weight(weights +
                                                                   static_cast<std::size_t>(hidden / kMxfp4BlockWeights) *
                                                                       kMxfp4BlockBytes,
                                                               hidden % kMxfp4BlockWeights)
                                         : decode_iq2xxs_weight(weights +
                                                                    static_cast<std::size_t>(hidden / kIq2xxsBlockWeights) *
                                                                        kIq2xxsBlockBytes,
                                                                hidden % kIq2xxsBlockWeights);
                sum += activation[hidden] * weight;
            }
            output[output_index] = sum;
        }
    }
    return Status::ok;
}

const char* status_string(Status status) noexcept {
    switch (status) {
        case Status::ok: return "ok";
        case Status::null_pointer: return "null pointer";
        case Status::invalid_batch: return "invalid batch";
        case Status::invalid_dimensions: return "invalid dimensions";
        case Status::invalid_core_count: return "invalid core count";
        case Status::invalid_expert: return "invalid expert";
        case Status::insufficient_weight_bytes: return "insufficient weight bytes";
        case Status::cuda_unavailable: return "CUDA unavailable";
        case Status::cuda_error: return "CUDA error";
    }
    return "unknown status";
}

}  // namespace sm86_moe
