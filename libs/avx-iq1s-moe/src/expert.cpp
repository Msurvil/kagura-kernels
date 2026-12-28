// Copyright (c) 2026 Cleanroom Contributors
// SPDX-License-Identifier: MIT
#include "expert_internal.hpp"
#include "simd_internal.hpp"

#include <algorithm>
#include <limits>
#include <memory>
#include <new>

namespace iq1s_moe {
namespace {

constexpr std::size_t kMaxBytes = std::numeric_limits<std::ptrdiff_t>::max();
constexpr std::size_t kAlignment = alignof(Int8ActivationBlock);
static_assert(kBlockWeights == kActivationBlockWeights);
static_assert(kBlockWeights * sizeof(float) % kAlignment == 0U);

bool valid_dims(std::size_t hidden, std::size_t inter) noexcept {
    return hidden != 0U && inter != 0U && hidden % kBlockWeights == 0U &&
           inter % kBlockWeights == 0U &&
           hidden / kBlockWeights <= kMaxBytes / sizeof(IQ1SBlock) / inter;
}

bool valid_rows(const IQ1SBlock *data, std::size_t rows, std::size_t width,
                std::size_t stride) noexcept {
    // Only the final row's actual blocks need to be readable, not its padding.
    return data != nullptr && reinterpret_cast<std::uintptr_t>(data) % alignof(IQ1SBlock) == 0U &&
           stride >= width && stride <= (kMaxBytes / sizeof(IQ1SBlock) - width) / (rows - 1U);
}

} // namespace

bool ExpertView::valid() const noexcept {
    const auto h = hidden_dim / kBlockWeights;
    const auto i = inter_dim / kBlockWeights;
    return valid_dims(hidden_dim, inter_dim) &&
           valid_rows(gate, inter_dim, h, gate_stride) &&
           valid_rows(up, inter_dim, h, up_stride) &&
           valid_rows(down, hidden_dim, i, down_stride);
}

std::size_t scratch_bytes(std::size_t hidden_dim, std::size_t inter_dim,
                          std::size_t max_batch) noexcept {
    if (!valid_dims(hidden_dim, inter_dim) || max_batch == 0U) return 0U;
    const auto width = std::max(hidden_dim, inter_dim);
    if (width > kMaxBytes / sizeof(float) / max_batch) return 0U;
    const auto hidden_bytes = max_batch * inter_dim * sizeof(float);
    // Input and intermediate quantizations have disjoint lifetimes.
    const auto blocks = max_batch * (width / kActivationBlockWeights);
    const auto padding = kAlignment - 1U;
    if (hidden_bytes > kMaxBytes - padding ||
        blocks > (kMaxBytes - padding - hidden_bytes) / sizeof(Int8ActivationBlock)) return 0U;
    return padding + hidden_bytes + blocks * sizeof(Int8ActivationBlock);
}

void detail::TokenBatch::dot(const IQ1SBlock *blocks, std::size_t block_count,
                             float *values) const noexcept {
#if defined(IQ1S_HAVE_AVXVNNI)
    if (path == SimdPath::AvxVnni) {
        if (count == 1U) values[0] = dot_iq1s_vnni(blocks, block_count, activations[0]);
        else dot_iq1s_vnni_multi(blocks, block_count, activations.data(), count, values);
        return;
    }
#endif
    if (path == SimdPath::Avx2Fma) {
        if (count == 1U) values[0] = dot_iq1s_avx2(blocks, block_count, inputs[0]);
        else dot_iq1s_avx2_multi(blocks, block_count, inputs.data(), count, values);
        return;
    }
    for (std::size_t slot = 0; slot < count; ++slot) {
        values[slot] = dot_iq1s_scalar(blocks, block_count, inputs[slot]);
    }
}

void detail::TokenBatch::gate_up(const ExpertView &expert, std::size_t begin,
                                 std::size_t end) const noexcept {
    const std::size_t blocks = expert.hidden_dim / kBlockWeights;
    std::array<float, limit> gate{}, up{};
    for (std::size_t row = begin; row < end; ++row) {
        dot(expert.gate + row * expert.gate_stride, blocks, gate.data());
        dot(expert.up + row * expert.up_stride, blocks, up.data());
        for (std::size_t slot = 0; slot < count; ++slot) {
            outputs[slot][row] = silu(gate[slot]) * up[slot];
        }
    }
}

void detail::TokenBatch::down(const ExpertView &expert, std::size_t begin,
                              std::size_t end) const noexcept {
    const std::size_t blocks = expert.inter_dim / kBlockWeights;
    std::array<float, limit> values{};
    for (std::size_t row = begin; row < end; ++row) {
        dot(expert.down + row * expert.down_stride, blocks, values.data());
        for (std::size_t slot = 0; slot < count; ++slot) {
            outputs[slot][row] = values[slot];
        }
    }
}

bool expert_forward(const ExpertView &expert, std::span<const float> input,
                    std::size_t tokens, std::span<float> output,
                    std::span<std::byte> scratch, SimdPath path) noexcept {
    const auto h = expert.hidden_dim;
    const auto i = expert.inter_dim;
    const auto required = scratch_bytes(h, i, tokens);
    if (required == 0U || !expert.valid() || !simd_path_available(path) ||
        input.size() / h < tokens || output.size() / h < tokens || scratch.size() < required) {
        return false;
    }

    // Start array lifetimes in the caller's byte buffer. Both arrays are
    // trivially destructible and the FP32 rows preserve 32-byte alignment.
    void *storage = scratch.data();
    auto space = scratch.size();
    if (!std::align(kAlignment, required - (kAlignment - 1U), storage, space)) return false;
    auto *hidden = ::new (storage) float[tokens * i];
    const auto h_blocks = h / kActivationBlockWeights;
    const auto i_blocks = i / kActivationBlockWeights;
    Int8ActivationBlock *packed = nullptr;
    if (path == SimdPath::AvxVnni) {
        auto *start = static_cast<std::byte *>(storage) + tokens * i * sizeof(float);
        packed = ::new (start) Int8ActivationBlock[tokens * std::max(h_blocks, i_blocks)];
        quantize_activations(input, tokens, h, {packed, tokens * h_blocks}, true);
    }

    for (std::size_t first = 0; first < tokens; first += detail::TokenBatch::limit) {
        detail::TokenBatch batch{path, std::min(detail::TokenBatch::limit, tokens - first)};
        for (std::size_t slot = 0; slot < batch.count; ++slot) {
            const auto token = first + slot;
            batch.inputs[slot] = input.data() + token * h;
            batch.outputs[slot] = hidden + token * i;
            if (packed) batch.activations[slot] = packed + token * h_blocks;
        }
        batch.gate_up(expert, 0U, i);
    }
    if (packed) {
        quantize_activations({hidden, tokens * i}, tokens, i, {packed, tokens * i_blocks}, true);
    }
    for (std::size_t first = 0; first < tokens; first += detail::TokenBatch::limit) {
        detail::TokenBatch batch{path, std::min(detail::TokenBatch::limit, tokens - first)};
        for (std::size_t slot = 0; slot < batch.count; ++slot) {
            const auto token = first + slot;
            batch.inputs[slot] = hidden + token * i;
            batch.outputs[slot] = output.data() + token * h;
            if (packed) batch.activations[slot] = packed + token * i_blocks;
        }
        batch.down(expert, 0U, h);
    }
    return true;
}

} // namespace iq1s_moe
