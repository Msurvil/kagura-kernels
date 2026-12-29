// SPDX-License-Identifier: MIT
#include "internal.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <new>

namespace iq3xxs {
namespace {

constexpr auto max_bytes = static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max());
constexpr std::size_t alignment = std::max(alignof(BlockQ8K), alignof(float));
static_assert(sizeof(BlockQ8K) % alignof(float) == 0);

} // namespace

bool MatrixView::valid() const noexcept {
    if (!data || !rows || !cols || cols % QK_K) return false;
    const auto packed = cols / QK_K * sizeof(BlockIQ3XXS);
    const auto step = detail::row_bytes(*this);
    if (step < packed || step > max_bytes || (rows - 1) > (max_bytes - packed) / step)
        return false;
    const auto end_offset = (rows - 1) * step + packed - 1;
    return reinterpret_cast<std::uintptr_t>(data) <=
           std::numeric_limits<std::uintptr_t>::max() - end_offset;
}

bool ExpertView::valid() const noexcept {
    return gate_matrix().valid() && up_matrix().valid() && down_matrix().valid();
}

bool gemv(MatrixView w, std::size_t m, std::span<const BlockQ8K> x,
          std::span<float> y, Backend backend) noexcept {
    if (!w.valid() || !m || m > max_batch || x.size() / m < w.cols / QK_K || y.size() / m < w.rows)
        return false;
    const auto kernel = detail::resolve(backend);
    if (!kernel) return false;
    kernel(w, m, x.data(), y.data());
    return true;
}

std::size_t scratch_bytes(const ExpertView& e, std::size_t m) noexcept {
    if (!m || m > max_batch || !e.valid()) return 0;
    const auto n = std::max(e.hidden_dim, e.inter_dim);
    if (n > max_bytes / sizeof(float) / m) return 0;
    const auto qbytes = (n / QK_K) * m * sizeof(BlockQ8K);
    const auto available = max_bytes - (alignment - 1) - qbytes;
    if (e.inter_dim > available / (2 * sizeof(float)) / m) return 0;
    return alignment - 1 + qbytes + 2 * m * e.inter_dim * sizeof(float);
}

bool forward(const ExpertView& e, std::size_t m, std::span<const float> x,
             std::span<float> y, std::span<std::byte> scratch, Backend backend) noexcept {
    const auto required = scratch_bytes(e, m);
    if (!required || scratch.size() < required || x.size() < e.hidden_dim * m ||
        y.size() < e.hidden_dim * m) return false;
    const auto kernel = detail::resolve(backend);
    if (!kernel) return false;

    void* start = scratch.data();
    auto space = scratch.size();
    if (!std::align(alignment, required - (alignment - 1), start, space)) return false;
    const auto nq = std::max(e.hidden_dim, e.inter_dim) / QK_K * m;
    const auto n = e.inter_dim * m;
    // Non-allocating placement new starts object lifetimes in caller storage.
    auto* q = ::new (start) BlockQ8K[nq];
    auto* gate = ::new (static_cast<std::byte*>(start) + nq * sizeof(BlockQ8K)) float[2 * n];
    auto* up = gate + n;
    if (!quantize_q8_k(x.first(m * e.hidden_dim), {q, nq})) return false;
    kernel(e.gate_matrix(), m, q, gate);
    kernel(e.up_matrix(), m, q, up);
    for (std::size_t i = 0; i < n; ++i)
        gate[i] = (gate[i] / (1.0f + std::exp(-gate[i]))) * up[i];
    if (!quantize_q8_k({gate, n}, {q, nq})) return false;
    kernel(e.down_matrix(), m, q, y.data());
    return true;
}

} // namespace iq3xxs
