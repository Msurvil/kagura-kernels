// SPDX-License-Identifier: MIT
#include "internal.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <new>

namespace q5k {

bool MatrixView::valid() const noexcept {
    if (!rows || !cols || cols % QK_K || !data.data()) return false;
    const auto width = cols / QK_K * sizeof(BlockQ5K);
    return row_stride_bytes >= width && data.size() >= width &&
           rows - 1 <= (data.size() - width) / row_stride_bytes;
}

bool ExpertView::valid() const noexcept {
    return gate.valid() && up.valid() && down.valid() &&
           gate.rows == up.rows && gate.cols == up.cols &&
           gate.rows == down.cols && gate.cols == down.rows;
}

bool gemv_reference(const MatrixView& w, std::span<const float> input,
                    std::span<float> output) noexcept {
    if (!w.valid() || input.size() < w.cols || output.size() < w.rows) return false;
    float decoded[QK_K];
    for (std::size_t r = 0; r < w.rows; ++r) {
        const auto* row = w.data.data() + r * w.row_stride_bytes;
        float sum = 0;
        for (std::size_t b = 0; b < w.cols / QK_K; ++b) {
            const auto block = detail::load<BlockQ5K>(row + b * sizeof(BlockQ5K));
            detail::dequant_block(block, decoded);
            for (std::size_t j = 0; j < QK_K; ++j)
                sum += decoded[j] * input[b * QK_K + j];
        }
        output[r] = sum;
    }
    return true;
}

bool gemv(const MatrixView& w, std::size_t m, std::span<const BlockQ8K> input,
          std::span<float> output, Backend backend) noexcept {
    if (!w.valid() || m == 0 || m > max_tokens ||
        input.size() / m < w.cols / QK_K || output.size() / m < w.rows) return false;
    const auto run = detail::resolve(backend);
    if (!run) return false;
    run(w, m, input.data(), output.data());
    return true;
}

namespace {
constexpr std::size_t padding = alignof(BlockQ8K) - 1;
static_assert(alignof(BlockQ8K) == alignof(float));
}  // namespace

std::size_t scratch_bytes(const ExpertView& e, std::size_t m) noexcept {
    if (m == 0 || m > max_tokens || !e.valid()) return 0;
    const auto limit = static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max());
    const auto blocks = std::max(e.gate.cols, e.gate.rows) / QK_K;
    if (blocks > (limit - padding) / (m * sizeof(BlockQ8K))) return 0;
    const auto bytes = padding + m * blocks * sizeof(BlockQ8K);
    if (e.gate.rows > (limit - bytes) / (2 * m * sizeof(float))) return 0;
    return bytes + 2 * m * e.gate.rows * sizeof(float);
}

bool forward(const ExpertView& e, std::size_t m, std::span<const float> input,
             std::span<float> output, std::span<std::byte> scratch, Backend backend) noexcept {
    const auto bytes = scratch_bytes(e, m);
    if (!bytes || scratch.size() < bytes || input.size() / m < e.gate.cols ||
        output.size() / m < e.gate.cols) return false;
    const auto run = detail::resolve(backend);
    if (!run) return false;

    const auto h = e.gate.cols;
    const auto n = m * e.gate.rows;
    const auto capacity = m * (std::max(h, e.gate.rows) / QK_K);
    void* start = scratch.data();
    auto space = scratch.size();
    auto* base = static_cast<std::byte*>(std::align(alignof(BlockQ8K), bytes - padding, start, space));
    auto* q = ::new (base) BlockQ8K[capacity];
    auto* gate = ::new (base + capacity * sizeof(BlockQ8K)) float[2 * n];
    auto* up = gate + n;

    if (!quantize_q8k(input.first(m * h), {q, capacity})) return false;
    run(e.gate, m, q, gate);
    run(e.up, m, q, up);
    for (std::size_t i = 0; i < n; ++i) {
        const float x = gate[i];
        const float t = std::exp(-std::abs(x));
        const float sigmoid = (x < 0 ? t : 1.0f) / (1.0f + t);
        gate[i] = (x * sigmoid) * up[i];
    }
    if (!quantize_q8k({gate, n}, {q, capacity})) return false;
    run(e.down, m, q, output.data());
    return true;
}

}  // namespace q5k
