// SPDX-License-Identifier: MIT
#include "internal.hpp"

#include <algorithm>
#include <cmath>
#include <memory>
#include <new>

namespace q2k {

MatrixView MatrixView::dense(std::span<const BlockQ2K> storage, std::size_t rows,
                             std::size_t cols) noexcept {
    return {std::as_bytes(storage), rows, cols, cols / QK_K * sizeof(BlockQ2K)};
}

bool MatrixView::valid() const noexcept {
    if (!rows || !cols || cols % QK_K || !data.data()) return false;
    const auto width = cols / QK_K * sizeof(BlockQ2K);
    // The last row needs no trailing padding. Divide to avoid stride overflow.
    return row_stride_bytes >= width && data.size() >= width &&
           rows - 1 <= (data.size() - width) / row_stride_bytes;
}

bool ExpertView::valid() const noexcept {
    return gate.valid() && up.valid() && down.valid() &&
           up.rows == gate.rows && up.cols == gate.cols &&
           down.rows == gate.cols && down.cols == gate.rows;
}

Status matmul(MatrixView weights, std::span<const BlockQ8K> input, std::size_t tokens,
              std::span<float> out, Backend backend) noexcept {
    if (!weights.valid() || !tokens || tokens > max_tokens ||
        weights.cols / QK_K > input.size() / tokens || weights.rows > out.size() / tokens)
        return Status::invalid_argument;
    const auto run = detail::resolve(backend);
    if (!run) return Status::unsupported_backend;
    run(weights, input.data(), tokens, out.data());
    return Status::ok;
}

namespace {
constexpr auto alignment = alignof(BlockQ8K);
static_assert(alignment >= alignof(float));

std::size_t activation_blocks(ExpertView expert, std::size_t tokens) noexcept {
    return std::max(expert.hidden_size(), expert.intermediate_size()) / QK_K * tokens;
}
}  // namespace

std::size_t scratch_bytes(ExpertView expert, std::size_t tokens) noexcept {
    if (!expert.valid() || !tokens || tokens > max_tokens) return 0;
    constexpr auto limit = std::numeric_limits<std::size_t>::max();
    const auto blocks = activation_blocks(expert, tokens);
    if (blocks > (limit - (alignment - 1)) / sizeof(BlockQ8K)) return 0;
    const auto qbytes = blocks * sizeof(BlockQ8K) + alignment - 1;
    const auto per_channel = 2 * tokens * sizeof(float);
    if (expert.intermediate_size() > (limit - qbytes) / per_channel) return 0;
    return qbytes + expert.intermediate_size() * per_channel;
}

Status forward(ExpertView expert, std::span<const float> input, std::size_t tokens,
               std::span<float> out, std::span<std::byte> scratch, Backend backend) noexcept {
    const auto required = scratch_bytes(expert, tokens);
    if (!required || expert.hidden_size() > input.size() / tokens ||
        expert.hidden_size() > out.size() / tokens) return Status::invalid_argument;
    if (scratch.size() < required) return Status::insufficient_scratch;
    const auto run = detail::resolve(backend);
    if (!run) return Status::unsupported_backend;

    const auto blocks = activation_blocks(expert, tokens);
    const auto channels = expert.intermediate_size() * tokens;
    void* start = scratch.data();
    auto space = scratch.size();
    std::align(alignment, required - (alignment - 1), start, space);
    auto* q = ::new (start) BlockQ8K[blocks];
    auto* gate = ::new (static_cast<std::byte*>(start) + blocks * sizeof(BlockQ8K))
        float[2 * channels];
    auto* up = gate + channels;

    auto status = quantize_q8k(input.first(expert.hidden_size() * tokens), {q, blocks});
    if (status != Status::ok) return status;
    run(expert.gate, q, tokens, gate);
    run(expert.up, q, tokens, up);
    for (std::size_t i = 0; i < channels; ++i)
        gate[i] = (gate[i] / (1.0f + std::exp(-gate[i]))) * up[i];

    status = quantize_q8k({gate, channels}, {q, blocks});
    if (status != Status::ok) return status;
    run(expert.down, q, tokens, out.data());
    return Status::ok;
}

}  // namespace q2k
