// SPDX-License-Identifier: MIT
#include "detail.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <new>

namespace iq4xs {
namespace {

constexpr std::size_t max_bytes = std::numeric_limits<std::ptrdiff_t>::max();
constexpr std::size_t alignment = alignof(BlockQ8K);
static_assert(alignment >= alignof(float) && sizeof(BlockQ8K) % alignof(float) == 0);

bool valid_batch(std::size_t m) noexcept { return m >= 1 && m <= 8; }

} // namespace

bool MatrixView::valid() const noexcept {
    if (rows == 0 || cols == 0 || cols % QK_K || bytes.data() == nullptr ||
        bytes.size() > max_bytes || stride_bytes > max_bytes) return false;
    const std::size_t width = (cols / QK_K) * sizeof(BlockIQ4XS);
    return stride_bytes >= width && bytes.size() >= width &&
           rows - 1 <= (bytes.size() - width) / stride_bytes;
}

bool ExpertView::valid() const noexcept {
    return gate.valid() && up.valid() && down.valid() &&
           up.rows == gate.rows && up.cols == gate.cols &&
           down.rows == gate.cols && down.cols == gate.rows;
}

bool gemv_fp32(MatrixView w, std::span<const float> x,
               std::span<float> y, std::size_t m) noexcept {
    if (!w.valid() || !valid_batch(m) || w.cols > x.size() / m || w.rows > y.size() / m)
        return false;
    for (std::size_t r = 0; r < w.rows; ++r) {
        float sums[8]{};
        const auto* row = w.bytes.data() + r * w.stride_bytes;
        for (std::size_t b = 0; b < w.cols / QK_K; ++b) {
            std::array<float, QK_K> values;
            dequantize_iq4xs(detail::load_block(row + b * sizeof(BlockIQ4XS)), values);
            for (std::size_t t = 0; t < m; ++t) {
                const auto* input = x.data() + t * w.cols + b * QK_K;
                for (std::size_t j = 0; j < QK_K; ++j) sums[t] += values[j] * input[j];
            }
        }
        for (std::size_t t = 0; t < m; ++t) y[t * w.rows + r] = sums[t];
    }
    return true;
}

void detail::scalar(MatrixView w, const BlockQ8K* x, float* y, std::size_t m) noexcept {
    const auto blocks = w.cols / QK_K;
    for (std::size_t r = 0; r < w.rows; ++r) {
        float sums[8]{};
        const auto* row = w.bytes.data() + r * w.stride_bytes;
        for (std::size_t b = 0; b < blocks; ++b) {
            const auto block = load_block(row + b * sizeof(BlockIQ4XS));
            int dots[8]{};
            for (unsigned g = 0; g < 8; ++g) {
                const int ls = scale(block, g);
                std::int8_t weights[32];
                for (unsigned j = 0; j < 16; ++j) {
                    const auto code = block.qs[16 * g + j];
                    weights[j] = kvalues_iq4nl[code & 15];
                    weights[16 + j] = kvalues_iq4nl[code >> 4];
                }
                for (std::size_t t = 0; t < m; ++t) {
                    const auto* a = x[t * blocks + b].qs + 32 * g;
                    int partial = 0;
                    for (unsigned j = 0; j < 32; ++j) partial += a[j] * weights[j];
                    dots[t] += ls * partial;
                }
            }
            const float d = half_to_float(block.d);
            for (std::size_t t = 0; t < m; ++t)
                sums[t] += static_cast<float>(dots[t]) * (d * x[t * blocks + b].d);
        }
        for (std::size_t t = 0; t < m; ++t) y[t * w.rows + r] = sums[t];
    }
}

bool gemv(MatrixView w, std::span<const BlockQ8K> x, std::span<float> y,
          std::size_t m, Backend backend) noexcept {
    if (!w.valid() || !valid_batch(m) || w.cols / QK_K > x.size() / m ||
        w.rows > y.size() / m) return false;
    const auto kernel = detail::resolve(backend);
    if (!kernel) return false;
    kernel(w, x.data(), y.data(), m);
    return true;
}

std::size_t scratch_bytes(const ExpertView& expert, std::size_t m) noexcept {
    if (!expert.valid() || !valid_batch(m)) return 0;
    const auto blocks = std::max(expert.gate.rows, expert.gate.cols) / QK_K;
    if (blocks > (max_bytes - alignment + 1) / sizeof(BlockQ8K) / m) return 0;
    const auto base = alignment - 1 + blocks * m * sizeof(BlockQ8K);
    if (expert.gate.rows > (max_bytes - base) / (2 * sizeof(float)) / m) return 0;
    return base + 2 * expert.gate.rows * m * sizeof(float);
}

bool forward(const ExpertView& expert, std::span<const float> x, std::span<float> y,
             std::size_t m, std::span<std::byte> scratch, Backend backend) noexcept {
    const auto required = scratch_bytes(expert, m);
    const auto h = expert.gate.cols, i = expert.gate.rows;
    if (!required || scratch.size() < required || h > x.size() / m || h > y.size() / m)
        return false;
    const auto kernel = detail::resolve(backend);
    if (!kernel) return false;

    // Start object lifetimes in caller storage. Both arrays are trivially destructible.
    void* base = scratch.data();
    auto space = scratch.size();
    const auto count = std::max(h, i) / QK_K * m;
    if (!std::align(alignment, required - (alignment - 1), base, space)) return false;
    auto* q = ::new (base) BlockQ8K[count];
    auto* gate = ::new (static_cast<std::byte*>(base) + count * sizeof(BlockQ8K)) float[2 * i * m];
    auto* up = gate + i * m;

    if (!quantize_q8_k(x.first(h * m), {q, count})) return false;
    kernel(expert.gate, q, gate, m);
    kernel(expert.up, q, up, m);
    for (std::size_t j = 0; j < i * m; ++j) {
        const float v = gate[j];
        gate[j] = (v / (1.f + std::exp(-v))) * up[j];
    }
    if (!quantize_q8_k({gate, i * m}, {q, count})) return false;
    kernel(expert.down, q, y.data(), m);
    return true;
}

} // namespace iq4xs
