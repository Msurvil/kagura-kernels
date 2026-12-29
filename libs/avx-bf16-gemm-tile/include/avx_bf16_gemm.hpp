// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>

namespace avx_bf16 {

enum class Backend { Auto, Scalar, AVX2 };
enum class Status { Success, InvalidArgument, InsufficientScratch, UnsupportedBackend };

// Includes room for alignment. The same byte count works for all problem sizes.
[[nodiscard]] std::size_t gemm_bf16_scratch_bytes() noexcept;

// True if this build, the CPU and the OS all support the AVX2/FMA path.
[[nodiscard]] bool avx2_available() noexcept;

// Row-major C[m,n] = alpha * op(A)[m,k] * op(B)[k,n] + beta * C[m,n].
// BF16 elements are the high 16 bits of IEEE binary32. Leading dimensions
// count elements per physical row, before transposition. C and scratch must
// each be disjoint from all other buffers. Use private scratch per active call.
//
// Empty output is a no-op. Zero alpha or k ignores A and B. Zero beta ignores
// initial C. Scalar and calls without a product do not need scratch.
// Invalid arguments, unavailable backends and short scratch leave C untouched.
[[nodiscard]] Status gemm_bf16(
    std::size_t m, std::size_t n, std::size_t k,
    float alpha, const std::uint16_t* a, std::size_t lda,
    const std::uint16_t* b, std::size_t ldb,
    float beta, float* c, std::size_t ldc,
    void* scratch, std::size_t scratch_bytes,
    bool trans_a = false, bool trans_b = false, Backend backend = Backend::Auto) noexcept;

} // namespace avx_bf16
