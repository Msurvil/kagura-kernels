// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>

namespace mxfp8 {

inline constexpr int block_size = 32;

struct Shape {
    int m = 1;    // 1..8 independent tokens
    int n = 5120;
    int k_a = 2048;
    int k_b = 2048;
};

struct Group {
    const std::uint8_t* weights{}; // [n, k] E4M3fn
    const std::uint8_t* scales{};  // [n, k/32] E8M0
    const float* x{};              // [m, k]
};

struct Problem {
    Shape shape;
    Group wo_a;
    Group wo_b;
    const float* residual{}; // [m, n]
    float* y{};              // [m, n], may equal residual
};

// Contiguous, row-major buffers. The caller owns all storage. Writable
// ranges must be disjoint from other buffers except for y == residual.
[[nodiscard]] std::size_t workspace_floats(Shape shape) noexcept;

// Return false on invalid arguments, before writing output or workspace.
[[nodiscard]] bool fused_cpu(const Problem& problem) noexcept;
[[nodiscard]] bool unfused_cpu(const Problem& problem, float* workspace,
                               std::size_t count) noexcept;

} // namespace mxfp8
