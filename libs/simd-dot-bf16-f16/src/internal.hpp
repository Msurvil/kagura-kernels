// SPDX-License-Identifier: MIT
#pragma once

#include "simd_dot_bf16_f16.hpp"

namespace simd_dot::detail {

using u16 = std::uint16_t;
using std::size_t;

// Kahan summation across blocks keeps a long tail of small probabilities
// from disappearing when an early block contains the maximum.
struct BlockSum {
    float sum = 0;
    float compensation = 0;
    void add(float block) noexcept {
        const float corrected = block - compensation;
        const float next = sum + corrected;
        compensation = (next - sum) - corrected;
        sum = next;
    }
};

struct Kernels {
    void (*pack_bf)(const float*, u16*, size_t) noexcept;
    void (*pack_fp)(const float*, u16*, size_t) noexcept;
    void (*unpack_bf)(const u16*, float*, size_t) noexcept;
    void (*unpack_fp)(const u16*, float*, size_t) noexcept;
    float (*dot_bf32)(const u16*, const float*, size_t) noexcept;
    float (*dot_fp32)(const u16*, const float*, size_t) noexcept;
    float (*dot_bf16)(const u16*, const u16*, size_t) noexcept;
    float (*dot_fp16)(const u16*, const u16*, size_t) noexcept;
    void (*gemv_bf)(const u16*, const float*, float*, size_t, size_t, size_t) noexcept;
    void (*gemv_fp)(const u16*, const float*, float*, size_t, size_t, size_t) noexcept;
    // A null output selects log-sum-exp. Otherwise output aliases input.
    float (*normalize)(const float*, float*, size_t) noexcept;
    // Internal entry point for testing the exact polynomial used by normalize.
    void (*exp_array)(const float*, float*, size_t) noexcept;
};

extern const Kernels scalar;
extern const Kernels avx2;
const Kernels& kernels(Backend requested) noexcept;

} // namespace simd_dot::detail
