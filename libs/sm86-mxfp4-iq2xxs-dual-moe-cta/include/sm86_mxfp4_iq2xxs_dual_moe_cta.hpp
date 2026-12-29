// Copyright (c) 2026 Open Source Contributors
// SPDX-License-Identifier: MIT
#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>

namespace sm86_moe {

inline constexpr int kDefaultHiddenSize = 5120;
inline constexpr int kDefaultIntermediateSize = 2304;
inline constexpr int kMaxBatch = 8;
inline constexpr int kMxfp4BlockWeights = 32;
inline constexpr int kMxfp4BlockBytes = 17;
inline constexpr int kIq2xxsBlockWeights = 256;
inline constexpr int kIq2xxsBlockBytes = 66;

enum class WeightFormat : std::uint8_t {
    mxfp4 = 0,
    iq2xxs = 1,
};

enum class Status : std::uint8_t {
    ok = 0,
    null_pointer,
    invalid_batch,
    invalid_dimensions,
    invalid_core_count,
    invalid_expert,
    insufficient_weight_bytes,
    cuda_unavailable,
    cuda_error,
};

struct ExpertWeights {
    // One quantized [I][H] matrix in row-major order. Each row starts at
    // row_stride bytes and contains ceil(H/block_width) super-blocks.
    const std::uint8_t* data = nullptr;
    std::size_t bytes = 0;
    std::size_t row_stride = 0;
};

struct MoeProblem {
    int M = 0;
    int H = kDefaultHiddenSize;
    int I = kDefaultIntermediateSize;
    int N_core = 0;
    const float* activations = nullptr;  // [M][H]
    const ExpertWeights* experts = nullptr;
    int expert_count = 0;
    const int* slots = nullptr;          // [M], each slot indexes experts
    float* output = nullptr;             // [M][I]
};

// CUDA uses the same trivially-copyable problem and descriptor structures.
// stream is a cudaStream_t passed as an opaque pointer, or nullptr for the
// default stream. No allocations or auxiliary kernel launches occur here.
using StreamHandle = void*;

constexpr std::size_t mxfp4_row_bytes(int hidden_size) noexcept {
    if (hidden_size <= 0) return 0U;
    const std::size_t hidden = static_cast<std::size_t>(hidden_size);
    if (hidden > std::numeric_limits<std::size_t>::max() - (kMxfp4BlockWeights - 1U)) return 0U;
    const std::size_t blocks = (hidden + kMxfp4BlockWeights - 1U) / kMxfp4BlockWeights;
    return blocks > std::numeric_limits<std::size_t>::max() / kMxfp4BlockBytes
               ? 0U
               : blocks * kMxfp4BlockBytes;
}

constexpr std::size_t iq2xxs_row_bytes(int hidden_size) noexcept {
    if (hidden_size <= 0) return 0U;
    const std::size_t hidden = static_cast<std::size_t>(hidden_size);
    if (hidden > std::numeric_limits<std::size_t>::max() - (kIq2xxsBlockWeights - 1U)) return 0U;
    const std::size_t blocks = (hidden + kIq2xxsBlockWeights - 1U) / kIq2xxsBlockWeights;
    return blocks > std::numeric_limits<std::size_t>::max() / kIq2xxsBlockBytes
               ? 0U
               : blocks * kIq2xxsBlockBytes;
}

constexpr std::size_t mxfp4_storage_bytes(int hidden_size, int intermediate_size) noexcept {
    if (hidden_size <= 0 || intermediate_size <= 0) return 0U;
    const std::size_t row = mxfp4_row_bytes(hidden_size);
    const std::size_t intermediate = static_cast<std::size_t>(intermediate_size);
    return row == 0U || intermediate > std::numeric_limits<std::size_t>::max() / row
               ? 0U
               : row * intermediate;
}

constexpr std::size_t iq2xxs_storage_bytes(int hidden_size, int intermediate_size) noexcept {
    if (hidden_size <= 0 || intermediate_size <= 0) return 0U;
    const std::size_t row = iq2xxs_row_bytes(hidden_size);
    const std::size_t intermediate = static_cast<std::size_t>(intermediate_size);
    return row == 0U || intermediate > std::numeric_limits<std::size_t>::max() / row
               ? 0U
               : row * intermediate;
}

constexpr float mxfp4_value(std::uint8_t code) noexcept {
    constexpr float magnitudes[8] = {0.0F, 0.5F, 1.0F, 1.5F, 2.0F, 3.0F, 4.0F, 6.0F};
    const float magnitude = magnitudes[code & 0x07U];
    return (code & 0x08U) != 0U ? -magnitude : magnitude;
}

// Encode exactly the wire formats consumed by the CPU and CUDA kernels.
// The functions never allocate and return a status when the destination span
// is too small or the input shape is invalid.
Status encode_mxfp4(std::span<const float> values, int hidden_size, int intermediate_size,
                    std::span<std::uint8_t> destination) noexcept;
Status encode_iq2xxs(std::span<const float> values, int hidden_size, int intermediate_size,
                     std::span<std::uint8_t> destination) noexcept;

Status validate(const MoeProblem& problem) noexcept;
Status moe_gemv_cpu(const MoeProblem& problem) noexcept;
Status moe_gemv_cuda(const MoeProblem& problem, StreamHandle stream = nullptr) noexcept;

bool cuda_compiled() noexcept;
const char* status_string(Status status) noexcept;

// Public scalar decoders are useful for independent reference checks. The
// block pointers must point to one complete 17-byte or 66-byte super-block.
float decode_mxfp4_weight(const std::uint8_t* block, int index) noexcept;
float decode_iq2xxs_weight(const std::uint8_t* block, int index) noexcept;

}  // namespace sm86_moe
