// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>

namespace simd_dot {

enum class Backend { Auto, Scalar, AVX2 };

// Returns the actual backend. Unsupported requests always fall back to Scalar.
Backend resolve_backend(Backend requested = Backend::Auto) noexcept;

// The 16-bit types are raw encodings. Narrowing rounds to nearest, ties to even.
// NaNs retain sign and representable payload bits and are quieted.
std::uint16_t float_to_bf16(float x) noexcept;
std::uint16_t float_to_fp16(float x) noexcept;
float bf16_to_float(std::uint16_t bits) noexcept;
float fp16_to_float(std::uint16_t bits) noexcept;

// Array conversions require disjoint input and output buffers of n elements.
void fp32_to_bf16(const float* src, std::uint16_t* dst, std::size_t n,
                  Backend backend = Backend::Auto) noexcept;
void fp32_to_fp16(const float* src, std::uint16_t* dst, std::size_t n,
                  Backend backend = Backend::Auto) noexcept;
void bf16_to_fp32(const std::uint16_t* src, float* dst, std::size_t n,
                  Backend backend = Backend::Auto) noexcept;
void fp16_to_fp32(const std::uint16_t* src, float* dst, std::size_t n,
                  Backend backend = Backend::Auto) noexcept;

float dot_bf16_fp32(const std::uint16_t* a, const float* b, std::size_t n,
                    Backend backend = Backend::Auto) noexcept;
float dot_fp16_fp32(const std::uint16_t* a, const float* b, std::size_t n,
                    Backend backend = Backend::Auto) noexcept;
float dot_bf16_bf16(const std::uint16_t* a, const std::uint16_t* b, std::size_t n,
                    Backend backend = Backend::Auto) noexcept;
float dot_fp16_fp16(const std::uint16_t* a, const std::uint16_t* b, std::size_t n,
                    Backend backend = Backend::Auto) noexcept;

// Row-major W[rows,cols], X[m,cols], Y[m,rows] = X W^T. Y must be disjoint.
// Returns false without writing for m outside [1,8]. Zero columns produce zeros.
bool gemv_bf16_fp32(const std::uint16_t* w, const float* x, float* y,
                    std::size_t rows, std::size_t cols, std::size_t m,
                    Backend backend = Backend::Auto) noexcept;
bool gemv_fp16_fp32(const std::uint16_t* w, const float* x, float* y,
                    std::size_t rows, std::size_t cols, std::size_t m,
                    Backend backend = Backend::Auto) noexcept;

// Empty input is a no-op for softmax and has log-sum-exp of -infinity.
// NaNs propagate. Softmax splits mass uniformly over tied infinite maxima.
void softmax_fp32_inplace(float* x, std::size_t n,
                          Backend backend = Backend::Auto) noexcept;
float logsumexp_fp32(const float* x, std::size_t n,
                     Backend backend = Backend::Auto) noexcept;

} // namespace simd_dot
