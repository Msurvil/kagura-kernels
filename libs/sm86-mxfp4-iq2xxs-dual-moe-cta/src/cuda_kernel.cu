// Copyright (c) 2026 Open Source Contributors
// SPDX-License-Identifier: MIT
#include "sm86_mxfp4_iq2xxs_dual_moe_cta.hpp"
#include "iq2_tables.hpp"

#include <cuda_runtime.h>
#include <limits>

namespace sm86_moe {
namespace {

__device__ float device_half_to_float(std::uint16_t value) noexcept {
    const std::uint32_t sign = static_cast<std::uint32_t>(value & 0x8000U) << 16U;
    std::uint32_t exponent = (value >> 10U) & 0x1fU;
    std::uint32_t mantissa = value & 0x3ffU;
    if (exponent == 0U) {
        if (mantissa == 0U) {
            return __uint_as_float(sign);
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
    return __uint_as_float(sign | (exponent << 23U) | (mantissa << 13U));
}

__device__ float device_mxfp4_value(std::uint8_t code) noexcept {
    constexpr float magnitudes[8] = {0.0F, 0.5F, 1.0F, 1.5F, 2.0F, 3.0F, 4.0F, 6.0F};
    const float magnitude = magnitudes[code & 0x07U];
    return (code & 0x08U) != 0U ? -magnitude : magnitude;
}

__device__ float device_mxfp4_weight(const std::uint8_t* block, int index) noexcept {
    const std::uint8_t exponent = block[0];
    const float scale = __powf(2.0F, static_cast<float>(static_cast<int>(exponent) - 127));
    const std::uint8_t packed = block[1 + index / 2];
    const std::uint8_t code = static_cast<std::uint8_t>((index & 1) == 0 ? packed & 0x0fU : packed >> 4U);
    return scale * device_mxfp4_value(code);
}

__device__ float device_iq2xxs_weight(const std::uint8_t* block, int index) noexcept {
    const std::uint16_t d_bits = static_cast<std::uint16_t>(block[0]) |
                                 (static_cast<std::uint16_t>(block[1]) << 8U);
    const int group = index / 32;
    const int lane = index % 32;
    const int sub_group = lane / 8;
    const int sub_index = lane % 8;
    const unsigned word_offset = 2U + static_cast<unsigned>(group * 4) * 2U;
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
    const float d = device_half_to_float(d_bits);
    const float db = d * (0.5F + static_cast<float>((high >> 28U) & 0x0fU)) * 0.25F;
    const float sign = (iq2_tables::signs[sign_index] & static_cast<std::uint8_t>(1U << sub_index)) != 0U
                           ? -1.0F
                           : 1.0F;
    return db * static_cast<float>(grid_byte) * sign;
}

__global__ void dual_moe_gemv_kernel(MoeProblem problem) {
    const int output_index = static_cast<int>(blockIdx.x);
    const int row = output_index / problem.I;
    const int column = output_index - row * problem.I;
    if (row >= problem.M) {
        return;
    }
    const int slot = problem.slots[row];
    const ExpertWeights expert = problem.experts[slot];
    const bool use_mxfp4 = slot < problem.N_core;
    const float* activation = problem.activations + static_cast<std::size_t>(row) *
                                                   static_cast<std::size_t>(problem.H);
    const std::uint8_t* weights = expert.data + expert.row_stride * static_cast<std::size_t>(column);
    float sum = 0.0F;
    for (int hidden = static_cast<int>(threadIdx.x); hidden < problem.H; hidden += blockDim.x) {
        const std::uint8_t* block = nullptr;
        int index = 0;
        if (use_mxfp4) {
            block = weights + static_cast<std::size_t>(hidden / kMxfp4BlockWeights) * kMxfp4BlockBytes;
            index = hidden % kMxfp4BlockWeights;
            sum += activation[hidden] * device_mxfp4_weight(block, index);
        } else {
            block = weights + static_cast<std::size_t>(hidden / kIq2xxsBlockWeights) * kIq2xxsBlockBytes;
            index = hidden % kIq2xxsBlockWeights;
            sum += activation[hidden] * device_iq2xxs_weight(block, index);
        }
    }
    __shared__ float partial[256];
    partial[threadIdx.x] = sum;
    __syncthreads();
    for (unsigned stride = blockDim.x / 2U; stride > 0U; stride >>= 1U) {
        if (threadIdx.x < stride) {
            partial[threadIdx.x] += partial[threadIdx.x + stride];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0U) {
        problem.output[static_cast<std::size_t>(row) * static_cast<std::size_t>(problem.I) +
                       static_cast<std::size_t>(column)] = partial[0];
    }
}

Status validate_cuda_inputs(const MoeProblem& problem) noexcept {
    if (problem.M < 1 || problem.M > kMaxBatch) {
        return Status::invalid_batch;
    }
    if (problem.H < 1 || problem.I < 1) {
        return Status::invalid_dimensions;
    }
    if (problem.N_core < 0 || problem.N_core > problem.expert_count) {
        return Status::invalid_core_count;
    }
    if (problem.activations == nullptr || problem.experts == nullptr || problem.slots == nullptr ||
        problem.output == nullptr || problem.expert_count < 1) {
        return Status::null_pointer;
    }
    return Status::ok;
}

}  // namespace

bool cuda_compiled() noexcept { return true; }

Status moe_gemv_cuda(const MoeProblem& problem, StreamHandle stream) noexcept {
    const Status validation = validate_cuda_inputs(problem);
    if (validation != Status::ok) {
        return validation;
    }
    cudaFuncAttributes attributes{};
    cudaError_t error = cudaFuncGetAttributes(&attributes, dual_moe_gemv_kernel);
    if (error != cudaSuccess || attributes.localSizeBytes != 0U) {
        return Status::cuda_error;
    }
    const std::size_t block_count = static_cast<std::size_t>(problem.M) *
                                    static_cast<std::size_t>(problem.I);
    if (block_count > static_cast<std::size_t>(std::numeric_limits<unsigned int>::max())) {
        return Status::invalid_dimensions;
    }
    dual_moe_gemv_kernel<<<static_cast<unsigned int>(block_count), 256, 0,
                           reinterpret_cast<cudaStream_t>(stream)>>>(problem);
    error = cudaGetLastError();
    return error == cudaSuccess ? Status::ok : Status::cuda_error;
}

}  // namespace sm86_moe
