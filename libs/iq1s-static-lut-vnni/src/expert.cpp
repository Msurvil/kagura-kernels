// SPDX-License-Identifier: MIT
#include "internal.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <new>

namespace iq1s {
namespace {

constexpr auto limit = std::numeric_limits<std::size_t>::max();
constexpr auto alignment = alignof(BlockQ8K);
static_assert(alignment == alignof(float));

bool valid_batch(std::size_t m) noexcept {
    return m >= 1 && m <= max_tokens;
}

void reference(MatrixView matrix, std::size_t m, const float* x, float* y) noexcept {
    const std::size_t n = matrix.cols / QK_K;
    for (std::size_t row = 0; row < matrix.rows; ++row) {
        float accum[max_tokens]{};
        for (std::size_t b = 0; b < n; ++b) {
            float w[QK_K];
            dequantize(matrix.blocks[row * n + b], w);
            for (std::size_t t = 0; t < m; ++t) {
                const float* input = x + t * matrix.cols + b * QK_K;
                float dot = 0;
                for (std::size_t i = 0; i < QK_K; ++i) dot += w[i] * input[i];
                accum[t] += dot;
            }
        }
        for (std::size_t t = 0; t < m; ++t) y[t * matrix.rows + row] = accum[t];
    }
}

void quantize_batch(const float* x, std::size_t count, BlockQ8K* q) noexcept {
    for (std::size_t i = 0; i < count / QK_K; ++i) {
        quantize_q8_k(std::span<const float, QK_K>(x + i * QK_K, QK_K), q[i]);
    }
}

Status evaluate(ExpertView expert, std::size_t m, std::span<const float> x, std::span<float> y,
                std::span<std::byte> scratch, detail::Matvec matvec) noexcept {
    if (!expert.valid()) return Status::invalid_view;
    const std::size_t h = expert.gate.cols, i = expert.gate.rows;
    if (!valid_batch(m) || x.size() != m * h || y.size() != m * h)
        return Status::invalid_shape;
    const auto required = scratch_bytes(expert, m);
    if (scratch.size() < required) return Status::insufficient_scratch;

    void* storage = scratch.data();
    std::size_t space = scratch.size();
    std::align(alignment, required - (alignment - 1), storage, space);
    auto* gate = ::new (storage) float[2 * m * i];
    auto* up = gate + m * i;
    BlockQ8K* q = nullptr;
    if (matvec) {
        auto* q_storage = static_cast<std::byte*>(storage) + 2 * m * i * sizeof(float);
        q = ::new (q_storage) BlockQ8K[m * (std::max(h, i) / QK_K)];
        quantize_batch(x.data(), m * h, q);
        matvec(expert.gate, m, q, gate);
        matvec(expert.up, m, q, up);
    } else {
        reference(expert.gate, m, x.data(), gate);
        reference(expert.up, m, x.data(), up);
    }
    for (std::size_t j = 0; j < m * i; ++j) {
        gate[j] = (gate[j] / (1.0f + std::exp(-gate[j]))) * up[j];
    }
    if (matvec) {
        quantize_batch(gate, m * i, q);
        matvec(expert.down, m, q, y.data());
    } else {
        reference(expert.down, m, gate, y.data());
    }
    return Status::ok;
}

} // namespace

bool MatrixView::valid() const noexcept {
    // Bound both the matrix size and all batch/scratch size arithmetic.
    constexpr auto max_dim = limit / max_tokens / 16;
    return rows && cols && rows <= max_dim && cols <= max_dim && cols % QK_K == 0 &&
           blocks.data() && blocks.size() % rows == 0 && blocks.size() / rows == cols / QK_K;
}

bool ExpertView::valid() const noexcept {
    return gate.valid() && up.valid() && down.valid() &&
           up.rows == gate.rows && up.cols == gate.cols &&
           down.cols == gate.rows && down.rows == gate.cols;
}

std::size_t scratch_bytes(ExpertView expert, std::size_t m) noexcept {
    if (!expert.valid() || !valid_batch(m)) return 0;
    const auto n = std::max(expert.gate.rows, expert.gate.cols) / QK_K;
    return alignment - 1 + m * (2 * expert.gate.rows * sizeof(float) + n * sizeof(BlockQ8K));
}

Status gemv_fp32(MatrixView matrix, std::size_t m, std::span<const float> x,
                 std::span<float> y) noexcept {
    if (!matrix.valid()) return Status::invalid_view;
    if (!valid_batch(m) || x.size() != m * matrix.cols || y.size() != m * matrix.rows)
        return Status::invalid_shape;
    reference(matrix, m, x.data(), y.data());
    return Status::ok;
}

Status gemv_q8(MatrixView matrix, std::size_t m, std::span<const BlockQ8K> x,
               std::span<float> y, Kernel kernel) noexcept {
    if (!matrix.valid()) return Status::invalid_view;
    if (!valid_batch(m) || x.size() != m * (matrix.cols / QK_K) || y.size() != m * matrix.rows)
        return Status::invalid_shape;
    auto matvec = detail::resolve(kernel);
    if (!matvec) return Status::unsupported_kernel;
    matvec(matrix, m, x.data(), y.data());
    return Status::ok;
}

Status forward(ExpertView expert, std::size_t m, std::span<const float> x,
               std::span<float> y, std::span<std::byte> scratch, Kernel kernel) noexcept {
    auto matvec = detail::resolve(kernel);
    if (!matvec) return Status::unsupported_kernel;
    return evaluate(expert, m, x, y, scratch, matvec);
}

Status forward_fp32(ExpertView expert, std::size_t m, std::span<const float> x,
                    std::span<float> y, std::span<std::byte> scratch) noexcept {
    return evaluate(expert, m, x, y, scratch, nullptr);
}

} // namespace iq1s
