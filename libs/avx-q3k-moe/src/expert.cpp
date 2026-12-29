// SPDX-License-Identifier: MIT
#include "internal.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <new>

namespace q3k {

bool MatrixView::valid() const noexcept {
    if (rows == 0 || cols == 0 || cols % QK_K != 0 || !data.data()) return false;
    const auto width = (cols / QK_K) * sizeof(BlockQ3K);
    return stride_bytes >= width && data.size() >= width &&
           rows - 1 <= (data.size() - width) / stride_bytes;
}

bool ExpertView::valid() const noexcept {
    return gate.valid() && up.valid() && down.valid() &&
           up.rows == gate.rows && up.cols == gate.cols &&
           down.rows == gate.cols && down.cols == gate.rows;
}

bool matvec(MatrixView w, std::size_t m, std::span<const BlockQ8K> x,
            std::span<float> y, Backend backend) noexcept {
    const auto kernel = detail::resolve(backend);
    if (!kernel || !w.valid() || m == 0 || m > max_tokens ||
        x.size() / m < w.cols / QK_K || y.size() / m < w.rows) return false;
    kernel(w, m, x.data(), y.data());
    return true;
}

namespace {
constexpr auto alignment = alignof(BlockQ8K);
static_assert(alignment >= alignof(float));
} // namespace

std::size_t scratch_bytes(const ExpertView& e, std::size_t m) noexcept {
    if (!e.valid() || m == 0 || m > max_tokens) return 0;
    const auto blocks = std::max(e.gate.cols, e.gate.rows) / QK_K;
    constexpr auto limit = std::numeric_limits<std::size_t>::max() - (alignment - 1);
    if (blocks > limit / m / sizeof(BlockQ8K)) return 0;
    const auto bytes = blocks * m * sizeof(BlockQ8K);
    if (e.gate.rows > (limit - bytes) / m / (2 * sizeof(float))) return 0;
    return alignment - 1 + bytes + e.gate.rows * m * 2 * sizeof(float);
}

bool forward(const ExpertView& e, std::size_t m, std::span<const float> x,
             std::span<float> y, std::span<std::byte> scratch, Backend backend) noexcept {
    const auto needed = scratch_bytes(e, m);
    const auto kernel = detail::resolve(backend);
    const auto h = e.gate.cols;
    const auto i = e.gate.rows;
    if (!needed || !kernel || scratch.size() < needed ||
        x.size() / m < h || y.size() / m < h) return false;

    const auto misalignment = reinterpret_cast<std::uintptr_t>(scratch.data()) % alignment;
    auto* base = scratch.data() + (alignment - misalignment) % alignment;
    const auto count = m * (std::max(h, i) / QK_K);
    // Non-allocating placement new starts the array lifetimes in caller storage.
    auto* q = ::new (base) BlockQ8K[count];
    auto* gate = ::new (base + count * sizeof(BlockQ8K)) float[2 * m * i];
    auto* up = gate + m * i;

    if (!quantize_q8k(x.first(m * h), {q, count})) return false;
    kernel(e.gate, m, q, gate);
    kernel(e.up, m, q, up);
    for (std::size_t j = 0; j < m * i; ++j) {
        const float v = gate[j];
        gate[j] = (v / (1.f + std::exp(-v))) * up[j];
    }
    if (!quantize_q8k({gate, m * i}, {q, count})) return false;
    kernel(e.down, m, q, y.data());
    return true;
}

} // namespace q3k
