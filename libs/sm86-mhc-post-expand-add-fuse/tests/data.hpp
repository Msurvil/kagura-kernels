#pragma once

#include <mhc/post_expand.hpp>

#include <cstdio>
#include <iterator>
#include <stdexcept>
#include <vector>

namespace sample {

using namespace mhc;
inline constexpr int layers = 40;

// Shared indexing for host and device fixtures. The input of layer zero stays
// immutable so every timed replay starts from the very same residual.
struct Views {
    int m;
    std::span<bf16> residual, routed, shared;
    std::span<float> post, mix;
    std::span<bf16> even, odd;
    Scratch scratch;

    Operation layer(int index = 0) const {
        const auto n = static_cast<std::size_t>(m) * hidden;
        const auto w = static_cast<std::size_t>(m) * streams;
        const auto l = static_cast<std::size_t>(index);
        auto input = index == 0 ? residual : (index % 2 ? even : odd);
        return {m, input, routed.subspan(l * n, n), shared.subspan(l * n, n),
                post.subspan(l * w, w), index % 2 ? odd : even,
                mix.subspan(l * w * streams, w * streams)};
    }
};

struct Data {
    int m;
    std::vector<bf16> residual, routed, shared;
    std::vector<float> post, mix;
    std::vector<bf16> even, odd, sum, expanded;

    explicit Data(int tokens, int depth = 1)
        : m(tokens), residual(m * streams * hidden), routed(depth * m * hidden),
          shared(routed.size()), post(depth * m * streams), mix(post.size() * streams),
          even(residual.size()), odd(residual.size()), sum(m * hidden), expanded(residual.size()) {
        std::uint32_t seed = 0xacf31245U + static_cast<unsigned>(m);
        auto random = [&] {
            seed = seed * 1664525U + 1013904223U;
            return static_cast<float>(seed >> 8) * 0x1p-23f - 1.0f;
        };
        for (auto& x : residual) x = bf16::from_float(random() * 2.0f);
        for (auto& x : routed) x = bf16::from_float(random());
        for (auto& x : shared) x = bf16::from_float(random() * 0.5f);
        for (auto& p : post) p = 0.5f + random() * 0.45f;
        for (std::size_t row = 0; row < post.size(); ++row) {
            for (int i = 0; i < streams; ++i) {
                mix[row * streams + i] = (row % streams == static_cast<unsigned>(i)
                                             ? 0.625f : 0.125f) + random() * 0.03f;
            }
        }
    }

    Views views() {
        return {m, residual, routed, shared, post, mix, even, odd, {sum, expanded}};
    }
};

inline void edge_inputs(Data& d) {
    // Exercise signed zeros, subnormals, overflow, both infinities and NaN payloads.
    constexpr bf16 edge[] = {{0}, {0x8000}, {1}, {0x8001}, {0x007f}, {0x0080}, {0xff7f},
                             {0x7f7f}, {0x7f80}, {0xff80}, {0xff81}, {0x7fc2}, {0x3f80}};
    for (std::size_t i = 0; i < d.residual.size(); ++i) {
        d.residual[i] = edge[i % std::size(edge)];
    }
    for (std::size_t i = 0; i < d.routed.size(); ++i) {
        d.routed[i] = edge[i / std::size(edge) % std::size(edge)];
        d.shared[i] = edge[i % std::size(edge)];
    }
    d.post[0] = 1.0f;
    d.post[1] = -0.0f;
    d.post[2] = -1.5f;
    d.post[3] = 0x1p-126f;
    // Cancellation exposes a missing BF16 round after either sum or expansion.
    for (int t = 0; t < d.m; ++t) {
        const int k = (t + 1) * hidden - 1;
        d.routed[k] = bf16::from_float(1.0f);
        d.shared[k] = bf16::from_float(t % 2 ? 0.0f : 0x1p-8f);
        d.post[t * streams] = t % 2 ? 0x1.01p0f : 1.0f;
        d.residual[t * streams * hidden + hidden - 1] = bf16::from_float(-1.0f);
    }
}

inline void compare(std::span<const bf16> actual, std::span<const bf16> expected) {
    if (actual.size() != expected.size()) throw std::runtime_error("size mismatch");
    for (std::size_t i = 0; i < expected.size(); ++i) {
        if (actual[i] != expected[i]) {
            std::fprintf(stderr, "BF16 mismatch at offset %zu, got %04x expected %04x\n",
                         i, unsigned(actual[i].bits), unsigned(expected[i].bits));
            throw std::runtime_error("bit parity failed");
        }
    }
}

inline void cpu_chain(Views data, bool fuse) {
    for (int l = 0; l < layers; ++l) {
        const auto op = data.layer(l);
        if (!(fuse ? fused(op) : split(op, data.scratch))) {
            throw std::runtime_error("invalid benchmark operation");
        }
    }
}

} // namespace sample
