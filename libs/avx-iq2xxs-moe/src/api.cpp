// SPDX-License-Identifier: MIT
#include "internal.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <new>

namespace iq2xxs {
namespace {
constexpr bool valid_batch(std::size_t m) noexcept {
    return m >= 1 && m <= max_batch;
}
} // namespace

bool MatrixView::valid() const noexcept {
    if (!rows || !cols || cols % QK) return false;
    const auto blocks = cols / QK;
    // Check the last accessed block without ever forming a wrapping product.
    return stride_blocks >= blocks && weights.size() >= blocks &&
           rows - 1 <= (weights.size() - blocks) / stride_blocks;
}

bool ExpertView::valid() const noexcept {
    return gate.valid() && up.valid() && down.valid() &&
           gate.cols == up.cols && gate.rows == up.rows &&
           down.cols == gate.rows && down.rows == gate.cols;
}

std::size_t ExpertView::scratch_bytes(std::size_t m) const noexcept {
    if (!valid_batch(m) || !valid()) return 0;
    constexpr auto slack = alignof(BlockQ8) - 1;
    constexpr auto limit = std::numeric_limits<std::size_t>::max();
    const auto groups = m * (std::max(gate.rows, gate.cols) / Q8_K);
    if (groups > (limit - slack) / sizeof(BlockQ8)) return 0;
    const auto fixed = slack + groups * sizeof(BlockQ8);
    if (gate.rows > (limit - fixed) / (2 * m * sizeof(float))) return 0;
    return fixed + 2 * m * gate.rows * sizeof(float);
}

bool quantize_q8(std::span<const float> x, std::span<BlockQ8> out, Backend backend) noexcept {
    if (x.empty() || x.size() % Q8_K || out.size() < x.size() / Q8_K) return false;
    detail::kernels(backend).quantize(x.data(), out.data(), x.size() / Q8_K);
    return true;
}

float dot_iq2xxs_q8(std::span<const BlockIQ2XXS> weights,
                    std::span<const BlockQ8> x, Backend backend) noexcept {
    if (weights.empty() || x.size() % 8 || x.size() / 8 != weights.size() ||
        weights.size() > std::numeric_limits<std::size_t>::max() / QK) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    const MatrixView row{weights, 1, weights.size() * QK, weights.size()};
    float result;
    detail::kernels(backend).gemv(row, x.data(), &result, 1);
    return result;
}

bool gemv_iq2xxs(MatrixView w, std::span<const BlockQ8> x, std::span<float> y,
                 std::size_t m, Backend backend) noexcept {
    if (!valid_batch(m) || !w.valid() || x.size() / m < w.cols / Q8_K ||
        y.size() / m < w.rows) return false;
    detail::kernels(backend).gemv(w, x.data(), y.data(), m);
    return true;
}

bool gemv_fp32(MatrixView w, std::span<const float> x, std::span<float> y, std::size_t m) noexcept {
    if (!valid_batch(m) || !w.valid() || x.size() / m < w.cols || y.size() / m < w.rows)
        return false;
    for (std::size_t r = 0; r < w.rows; ++r) {
        float sums[max_batch]{};
        for (std::size_t b = 0; b < w.cols / QK; ++b) {
            float decoded[QK];
            dequantize(w.weights[r * w.stride_blocks + b], decoded);
            for (std::size_t t = 0; t < m; ++t) {
                const auto* a = x.data() + t * w.cols + b * QK;
                for (std::size_t j = 0; j < QK; ++j) sums[t] += decoded[j] * a[j];
            }
        }
        for (std::size_t t = 0; t < m; ++t) y[t * w.rows + r] = sums[t];
    }
    return true;
}

bool forward(ExpertView expert, std::span<const float> x, std::span<float> y,
             std::span<std::byte> scratch, std::size_t m, Backend backend) noexcept {
    const auto needed = expert.scratch_bytes(m);
    const auto h = expert.gate.cols;
    const auto i = expert.gate.rows;
    if (!needed || scratch.size() < needed || x.size() / m < h || y.size() / m < h)
        return false;

    void* storage = scratch.data();
    auto space = scratch.size();
    const auto groups = m * (std::max(h, i) / Q8_K);
    auto* aligned = std::align(alignof(BlockQ8), groups * sizeof(BlockQ8), storage, space);
    auto* q = ::new (aligned) BlockQ8[groups];
    auto* projections = static_cast<std::byte*>(aligned) + groups * sizeof(BlockQ8);
    auto* gate = ::new (projections) float[2 * m * i];
    auto* up = gate + m * i;
    const auto ops = detail::kernels(backend);
    ops.quantize(x.data(), q, m * (h / Q8_K));
    ops.gemv(expert.gate, q, gate, m);
    ops.gemv(expert.up, q, up, m);
    for (std::size_t j = 0; j < m * i; ++j) {
        gate[j] = (gate[j] / (1.0f + std::exp(-gate[j]))) * up[j];
    }
    ops.quantize(gate, q, m * (i / Q8_K));
    ops.gemv(expert.down, q, y.data(), m);
    return true;
}

} // namespace iq2xxs
