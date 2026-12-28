// Copyright (c) 2026 Cleanroom Contributors
// SPDX-License-Identifier: MIT
#pragma once

#include "iq1s_moe/iq1s.hpp"
#include "iq1s_moe/activations.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace iq1s_moe {

class ThreadPool;
using ParallelTask = void (*)(void *, std::size_t) noexcept;

class QuantizedMatrix {
public:
    QuantizedMatrix() = default;
    QuantizedMatrix(std::size_t rows, std::size_t columns);

    [[nodiscard]] std::size_t rows() const noexcept { return rows_; }
    [[nodiscard]] std::size_t columns() const noexcept { return columns_; }
    [[nodiscard]] std::size_t blocks_per_row() const noexcept { return blocks_per_row_; }
    [[nodiscard]] const IQ1SBlock * row_blocks(std::size_t row) const noexcept;
    [[nodiscard]] IQ1SBlock * row_blocks(std::size_t row) noexcept;
    [[nodiscard]] const std::vector<IQ1SBlock> & blocks() const noexcept { return blocks_; }

    // Quantizes a row-major matrix. Dimensions must match and columns must be
    // a multiple of 256.
    void quantize(std::span<const float> row_major) noexcept;

private:
    std::size_t rows_ = 0;
    std::size_t columns_ = 0;
    std::size_t blocks_per_row_ = 0;
    std::vector<IQ1SBlock> blocks_;
};

struct ExpertWeights {
    ExpertWeights() = default;
    ExpertWeights(std::size_t hidden, std::size_t intermediate)
        : gate(intermediate, hidden), up(intermediate, hidden), down(hidden, intermediate) {}

    QuantizedMatrix gate;
    QuantizedMatrix up;
    QuantizedMatrix down;
};

class MoeModel {
public:
    MoeModel() = default;
    MoeModel(std::size_t hidden, std::size_t intermediate, std::size_t experts);

    [[nodiscard]] std::size_t hidden_size() const noexcept { return hidden_; }
    [[nodiscard]] std::size_t intermediate_size() const noexcept { return intermediate_; }
    [[nodiscard]] std::size_t expert_count() const noexcept { return experts_.size(); }
    [[nodiscard]] const ExpertWeights & expert(std::size_t index) const noexcept { return experts_[index]; }
    [[nodiscard]] ExpertWeights & expert(std::size_t index) noexcept { return experts_[index]; }

private:
    std::size_t hidden_ = 0;
    std::size_t intermediate_ = 0;
    std::vector<ExpertWeights> experts_;
};

inline constexpr std::size_t kMaxTopK = 8;
enum class SimdPath { Scalar, Avx2Fma, AvxVnni };
[[nodiscard]] SimdPath selected_simd_path() noexcept;
[[nodiscard]] bool simd_path_available(SimdPath path) noexcept;
[[nodiscard]] bool cpu_has_avx2_fma() noexcept;
[[nodiscard]] bool cpu_has_avx_vnni() noexcept;

// Borrowed IQ1_S rows. Gate/up are [inter_dim, hidden_dim], down is
// [hidden_dim, inter_dim]. Strides count blocks, including any row padding.
// The caller must keep all rows readable for the duration of the call.
struct ExpertView {
    const IQ1SBlock *gate = nullptr;
    const IQ1SBlock *up = nullptr;
    const IQ1SBlock *down = nullptr;
    std::size_t hidden_dim = 0;
    std::size_t inter_dim = 0;
    std::size_t gate_stride = hidden_dim / kBlockWeights;
    std::size_t up_stride = hidden_dim / kBlockWeights;
    std::size_t down_stride = inter_dim / kBlockWeights;

    [[nodiscard]] bool valid() const noexcept;
};

// Includes internal alignment for any byte address and all backends.
// Returns zero for invalid dimensions, zero batch size or size overflow.
[[nodiscard]] std::size_t scratch_bytes(std::size_t hidden_dim, std::size_t inter_dim,
                                        std::size_t max_batch) noexcept;

// Run one expert on a contiguous batch of FP32 rows [tokens, hidden_dim].
// Use separate input, output and scratch buffers. No allocation or pool.
// Invalid arguments or an unavailable path return false before any writes.
[[nodiscard]] bool expert_forward(const ExpertView &expert, std::span<const float> input,
                                  std::size_t tokens, std::span<float> output,
                                  std::span<std::byte> scratch,
                                  SimdPath path = selected_simd_path()) noexcept;

struct Route {
    std::array<std::uint32_t, kMaxTopK> expert{};
    std::array<float, kMaxTopK> weight{};
    std::uint32_t count = 0;
};

// Owns scratch space and a persistent pool. Use a separate workspace for each
// concurrent forward call. parallel_for is synchronous and non-reentrant.
class MoeWorkspace {
public:
    MoeWorkspace(std::size_t max_tokens, std::size_t hidden, std::size_t intermediate,
                 std::size_t threads = 0);
    ~MoeWorkspace();
    MoeWorkspace(const MoeWorkspace &) = delete;
    MoeWorkspace & operator=(const MoeWorkspace &) = delete;
    [[nodiscard]] std::size_t max_tokens() const noexcept { return max_tokens_; }
    [[nodiscard]] std::size_t hidden_size() const noexcept { return hidden_; }
    [[nodiscard]] std::size_t intermediate_size() const noexcept { return intermediate_; }
    [[nodiscard]] float * hidden_data() noexcept { return hidden_buffer_.data(); }
    [[nodiscard]] float * input_data() noexcept { return input_buffer_.data(); }
    [[nodiscard]] std::size_t thread_count() const noexcept;
    [[nodiscard]] std::size_t activation_blocks_per_row() const noexcept {
        return activation_blocks_per_row_;
    }
    [[nodiscard]] std::size_t route_sum_stride() const noexcept { return route_sum_stride_; }
    [[nodiscard]] Int8ActivationBlock * activation_data() noexcept {
        return activation_buffer_.data();
    }
    [[nodiscard]] Int8ActivationBlock * input_activation_data(std::size_t token) noexcept {
        return activation_buffer_.data() + token * activation_blocks_per_row_ * 2U;
    }
    [[nodiscard]] Int8ActivationBlock * hidden_activation_data(std::size_t token) noexcept {
        return input_activation_data(token) + activation_blocks_per_row_;
    }
    [[nodiscard]] float * expert_buffer_data() noexcept { return expert_buffer_.data(); }
    [[nodiscard]] float * route_sum_data() noexcept { return route_sum_.data(); }
    [[nodiscard]] std::uint32_t * active_token_data(std::size_t expert) noexcept {
        return active_tokens_.data() + expert * max_tokens_;
    }
    [[nodiscard]] const std::uint32_t * active_token_data(std::size_t expert) const noexcept {
        return active_tokens_.data() + expert * max_tokens_;
    }
    [[nodiscard]] std::size_t active_token_count(std::size_t expert) const noexcept {
        return active_counts_[expert];
    }
    void set_active_token_count(std::size_t expert, std::size_t count) noexcept {
        active_counts_[expert] = static_cast<std::uint32_t>(count);
    }
    [[nodiscard]] float * expert_hidden_data(std::size_t expert, std::size_t token) noexcept {
        return expert_hidden_buffer_.data() +
               (expert * max_tokens_ + token) * intermediate_size();
    }
    [[nodiscard]] Int8ActivationBlock * expert_hidden_activation_data(
        std::size_t expert, std::size_t token) noexcept {
        return hidden_activation_buffer_.data() +
               (expert * max_tokens_ + token) * activation_blocks_per_row_;
    }
    void parallel_for(std::size_t task_count, ParallelTask task, void *context) noexcept;

private:
    friend bool gated_mlp_forward(const MoeModel &, std::span<const float>, std::size_t,
                                  std::span<const Route>, std::span<float>, MoeWorkspace &) noexcept;
    friend bool gated_mlp_forward_bf16(const MoeModel &, std::span<const std::uint16_t>, std::size_t,
                                       std::span<const Route>, std::span<float>, MoeWorkspace &) noexcept;
    friend bool reference_moe_forward(const MoeModel &, std::span<const float>, std::size_t,
                                      std::span<const Route>, std::span<float>, MoeWorkspace &) noexcept;

    std::size_t max_tokens_;
    std::size_t hidden_;
    std::size_t intermediate_;
    std::vector<float> hidden_buffer_;
    std::vector<float> input_buffer_;
    std::size_t activation_blocks_per_row_;
    std::vector<Int8ActivationBlock> activation_buffer_;
    std::vector<float> expert_buffer_;
    std::vector<float> route_sum_;
    std::size_t route_sum_stride_;
    std::vector<std::uint32_t> active_tokens_;
    std::vector<std::uint32_t> active_counts_;
    std::vector<float> expert_hidden_buffer_;
    std::vector<Int8ActivationBlock> hidden_activation_buffer_;
    std::unique_ptr<ThreadPool> pool_;
};

// All forward functions return false for a dimension, route, or span mismatch.
// Workspace storage is allocated by its constructor and never resized in a
// forward call.
bool gated_mlp_forward(const MoeModel &model, std::span<const float> input,
                      std::size_t tokens, std::span<const Route> routes,
                      std::span<float> output, MoeWorkspace &workspace) noexcept;
bool gated_mlp_forward_bf16(const MoeModel &model, std::span<const std::uint16_t> input,
                            std::size_t tokens, std::span<const Route> routes,
                            std::span<float> output, MoeWorkspace &workspace) noexcept;
bool reference_moe_forward(const MoeModel &model, std::span<const float> input,
                           std::size_t tokens, std::span<const Route> routes,
                           std::span<float> output, MoeWorkspace &workspace) noexcept;

[[nodiscard]] std::vector<float> dequantize_matrix(const QuantizedMatrix &matrix);
[[nodiscard]] std::vector<float> explicit_moe_forward(const MoeModel &model,
                                                      std::span<const float> input,
                                                      std::size_t tokens,
                                                      std::span<const Route> routes);

} // namespace iq1s_moe
