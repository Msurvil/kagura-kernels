// SPDX-License-Identifier: MIT
#include "internal.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <new>

namespace iq2s {

bool MatrixView::valid() const noexcept {
    if (!rows || !cols || cols % QK_K || !bytes.data()) return false;
    const std::size_t width = cols / QK_K * sizeof(BlockIQ2S);
    const std::size_t step = stride();
    // Last row needs only its payload. Divide instead of multiplying untrusted sizes.
    return step >= width && bytes.size() >= width && (rows - 1) <= (bytes.size() - width) / step;
}

bool ExpertView::valid() const noexcept {
    return gate.valid() && up.valid() && down.valid() &&
           gate.rows == up.rows && gate.cols == up.cols &&
           down.rows == gate.cols && down.cols == gate.rows;
}

bool gemv_f32(const MatrixView& w, std::size_t tokens,
              std::span<const float> x, std::span<float> y) noexcept {
    if (!tokens || tokens > max_tokens || !w.valid() ||
        x.size() / tokens < w.cols || y.size() / tokens < w.rows) return false;
    for (std::size_t r = 0; r < w.rows; ++r) {
        const auto* row = w.bytes.data() + r * w.stride();
        float sums[max_tokens]{};
        for (std::size_t b = 0; b < w.cols / QK_K; ++b) {
            float weights[QK_K];
            dequantize(detail::load_block(row + b * sizeof(BlockIQ2S)), weights);
            for (std::size_t m = 0; m < tokens; ++m) {
                const float* values = x.data() + m * w.cols + b * QK_K;
                for (std::size_t j = 0; j < QK_K; ++j) sums[m] += values[j] * weights[j];
            }
        }
        for (std::size_t m = 0; m < tokens; ++m) y[m * w.rows + r] = sums[m];
    }
    return true;
}

bool gemv(const MatrixView& w, std::size_t tokens, std::span<const BlockQ8K> x,
          std::span<float> y, Backend backend) noexcept {
    if (!tokens || tokens > max_tokens || !w.valid() ||
        x.size() / tokens < w.cols / QK_K || y.size() / tokens < w.rows) return false;
    const auto kernel = detail::resolve(backend);
    if (!kernel) return false;
    kernel(w, tokens, x.data(), y.data());
    return true;
}

namespace {

constexpr std::size_t alignment = alignof(BlockQ8K);
static_assert(alignment >= alignof(float));

std::size_t q8_count(const ExpertView& e, std::size_t tokens) noexcept {
    return std::max(e.gate.cols, e.gate.rows) / QK_K * tokens;
}

} // namespace

std::size_t scratch_bytes(const ExpertView& e, std::size_t tokens) noexcept {
    if (!tokens || tokens > max_tokens || !e.valid()) return 0;
    const std::size_t count = q8_count(e, tokens);
    constexpr auto limit = std::numeric_limits<std::size_t>::max();
    if (count > (limit - (alignment - 1)) / sizeof(BlockQ8K)) return 0;
    const std::size_t prefix = count * sizeof(BlockQ8K) + (alignment - 1);
    if (e.gate.rows > (limit - prefix) / (2 * tokens * sizeof(float))) return 0;
    return prefix + 2 * tokens * e.gate.rows * sizeof(float);
}

bool forward(const ExpertView& e, std::size_t tokens, std::span<const float> x,
             std::span<float> y, std::span<std::byte> scratch, Backend backend) noexcept {
    const auto required = scratch_bytes(e, tokens);
    if (!required || scratch.size() < required ||
        x.size() / tokens < e.gate.cols || y.size() / tokens < e.gate.cols) return false;
    const auto kernel = detail::resolve(backend);
    if (!kernel) return false;

    const std::size_t capacity = q8_count(e, tokens);
    const std::size_t hidden = tokens * e.gate.rows;
    void* p = scratch.data();
    auto space = scratch.size();
    if (!std::align(alignment, required - (alignment - 1), p, space)) return false;
    // Start the lifetimes of trivially destructible arrays in caller-owned storage.
    auto* q = ::new (p) BlockQ8K[capacity];
    auto* gate = ::new (static_cast<std::byte*>(p) + capacity * sizeof(BlockQ8K)) float[2 * hidden];
    float* up = gate + hidden;
    if (!quantize_q8_k(x.first(tokens * e.gate.cols), {q, capacity})) return false;
    kernel(e.gate, tokens, q, gate);
    kernel(e.up, tokens, q, up);
    for (std::size_t j = 0; j < hidden; ++j) {
        gate[j] = (gate[j] / (1.0f + std::exp(-gate[j]))) * up[j];
    }
    if (!quantize_q8_k({gate, hidden}, {q, capacity})) return false;
    kernel(e.down, tokens, q, y.data());
    return true;
}

} // namespace iq2s
