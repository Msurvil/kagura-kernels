// SPDX-License-Identifier: MIT
#include "detail.hpp"

#include <algorithm>
#include <cmath>
#include <memory>
#include <new>

namespace avx_q4k_moe {
namespace {

constexpr auto max_bytes = static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max());
constexpr auto slack = alignof(BlockQ8K) - 1;
static_assert(alignof(BlockQ8K) >= alignof(float) && sizeof(BlockQ8K) % alignof(float) == 0);

bool valid_batch(std::size_t m) noexcept {
    return m >= 1 && m <= max_tokens;
}

} // namespace

void detail::quantize_scalar(const float* input, std::size_t count, BlockQ8K* dest) noexcept {
    for (std::size_t i = 0; i < count; ++i) {
        quantize_q8k(std::span<const float, QK_K>(input + i * QK_K, QK_K), dest[i]);
    }
}

Status quantize_q8k(std::span<const float> input, std::span<BlockQ8K> output,
                     Backend backend) noexcept {
    const auto count = input.size() / QK_K;
    if (!count || input.size() % QK_K || output.size() < count) return Status::InvalidArgument;
    const auto kernels = detail::resolve(backend);
    if (!kernels.quantize) return Status::UnsupportedBackend;
    kernels.quantize(input.data(), count, output.data());
    return Status::Ok;
}

bool MatrixView::valid(std::size_t rows, std::size_t cols) const noexcept {
    const auto width = cols / QK_K;
    if (!data || !rows || !width || cols % QK_K || row_stride < width ||
        block_count < width || block_count > max_bytes / sizeof(BlockQ4K) ||
        reinterpret_cast<std::uintptr_t>(data) % alignof(BlockQ4K)) {
        return false;
    }
    return rows - 1 <= (block_count - width) / row_stride;
}

bool ExpertView::valid() const noexcept {
    return gate.valid(inter_dim, hidden_dim) && up.valid(inter_dim, hidden_dim) &&
           down.valid(hidden_dim, inter_dim);
}

std::size_t scratch_bytes(std::size_t h, std::size_t i, std::size_t m) noexcept {
    if (!valid_batch(m) || !h || h % QK_K || !i || i % QK_K) return 0;
    // Both projections reuse one activation buffer. Bound products before
    // computing them, including the caller's float input/output extents.
    if (h > max_bytes / sizeof(float) / m || i > (max_bytes - slack) / (2 * sizeof(float)) / m)
        return 0;
    const auto floats = 2 * i * m * sizeof(float);
    const auto blocks = std::max(h, i) / QK_K * m;
    if (blocks > (max_bytes - slack - floats) / sizeof(BlockQ8K)) return 0;
    return slack + blocks * sizeof(BlockQ8K) + floats;
}

Status matmul_q8k(MatrixView weights, std::size_t rows, std::size_t cols, std::size_t m,
                  std::span<const BlockQ8K> input, std::span<float> output, Backend backend) noexcept {
    if (!weights.valid(rows, cols) || !valid_batch(m) ||
        input.size() / m < cols / QK_K || output.size() / m < rows) {
        return Status::InvalidArgument;
    }
    const auto kernels = detail::resolve(backend);
    if (!kernels.matmul) return Status::UnsupportedBackend;
    kernels.matmul(weights, rows, cols / QK_K, m, input.data(), output.data());
    return Status::Ok;
}

Status forward(const ExpertView& expert, std::size_t m, std::span<const float> input,
               std::span<float> output, std::span<std::byte> scratch, Backend backend) noexcept {
    const auto h = expert.hidden_dim, i = expert.inter_dim;
    const auto required = scratch_bytes(h, i, m);
    if (!required || !expert.valid() || input.size() < m * h || output.size() < m * h)
        return Status::InvalidArgument;
    if (scratch.size() < required) return Status::InsufficientScratch;
    const auto kernels = detail::resolve(backend);
    if (!kernels.matmul) return Status::UnsupportedBackend;

    void* storage = scratch.data();
    auto space = scratch.size();
    if (!std::align(alignof(BlockQ8K), required - slack, storage, space))
        return Status::InsufficientScratch;
    const auto count = m * (std::max(h, i) / QK_K);
    // Non-allocating placement new starts the array lifetimes in the byte buffer.
    auto* q = ::new (storage) BlockQ8K[count];
    auto* gate = ::new (static_cast<std::byte*>(storage) + count * sizeof(BlockQ8K)) float[2 * m * i];
    auto* up = gate + m * i;

    kernels.quantize(input.data(), m * h / QK_K, q);
    kernels.matmul(expert.gate, i, h / QK_K, m, q, gate);
    kernels.matmul(expert.up, i, h / QK_K, m, q, up);
    for (std::size_t n = 0; n < m * i; ++n) {
        gate[n] = (gate[n] / (1.0f + std::exp(-gate[n]))) * up[n];
    }
    kernels.quantize(gate, m * i / QK_K, q);
    kernels.matmul(expert.down, h, i / QK_K, m, q, output.data());
    return Status::Ok;
}

} // namespace avx_q4k_moe
