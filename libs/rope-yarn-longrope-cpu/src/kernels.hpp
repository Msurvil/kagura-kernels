// SPDX-License-Identifier: MIT
#pragma once

#include <rope/rope.hpp>

#include <array>
#include <cmath>

namespace rope::detail {

struct Segment {
    std::span<const Position> ids;
    std::size_t count;
};

struct Job {
    const Table& table;
    std::size_t n_heads, head_dim;
    Layout layout;
    std::array<Segment, 3> segments;
};

// x points at the first element of this section's first pair. In NeoX the
// second half is always a full rotary half away, even for a short section.
template <class T, Layout layout>
static inline void scalar_pairs(T* x, std::size_t pairs, std::size_t count,
                         const float* cos, const float* sin) noexcept {
    constexpr std::size_t stride = layout == Layout::NeoX ? 1 : 2;
    T* const y = x + (layout == Layout::NeoX ? pairs : 1);
    for (std::size_t i = 0; i < count; ++i) {
        const auto j = i * stride;
        const float a = static_cast<float>(x[j]);
        const float b = static_cast<float>(y[j]);
        x[j] = static_cast<T>(std::fma(a, cos[i], -(b * sin[i])));
        y[j] = static_cast<T>(std::fma(b, cos[i], a * sin[i]));
    }
}

template <class T, Layout layout, class Kernel>
static void traverse(T* data, const Job& job, Kernel kernel) {
    constexpr std::size_t stride = layout == Layout::NeoX ? 1 : 2;
    const std::size_t pairs = job.table.rotary_dim() / 2;
    const std::size_t tokens = job.segments[0].ids.size();
    for (std::size_t token = 0; token < tokens; ++token) {
        T* const base = data + token * job.n_heads * job.head_dim;
        std::size_t first = 0;
        for (const Segment& section : job.segments) {
            if (section.count == 0) {
                continue;
            }
            const auto row = job.table.row(static_cast<std::size_t>(section.ids[token]));
            for (std::size_t h = 0; h < job.n_heads; ++h) {
                kernel(base + h * job.head_dim + first * stride, pairs, section.count,
                       row.cos.data() + first, row.sin.data() + first);
            }
            first += section.count;
        }
    }
}

#ifdef ROPE_HAS_AVX2
template <class T>
void run_avx2(T* data, const Job& job);
#endif

} // namespace rope::detail
