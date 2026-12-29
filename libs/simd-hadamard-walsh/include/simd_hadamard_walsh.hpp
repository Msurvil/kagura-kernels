// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

namespace shw {

inline constexpr std::size_t max_size = 65536;
enum class Backend { Auto, Scalar, AVX2 };
enum class Status { Ok, InvalidSize, NullPointer, Overlap, InsufficientSigns, UnsupportedBackend };

// Bit i % 8 of byte i / 8 negates coordinate i when set. Rows share one mask.
using Signs = std::span<const std::uint8_t>;

[[nodiscard]] Backend native_backend() noexcept;
[[nodiscard]] bool backend_available(Backend backend) noexcept;

// Sizes are powers of two through max_size. Buffers may coincide or be disjoint.
// Rows are contiguous. No extra alignment is required. Errors leave output intact.
[[nodiscard]] Status fwht_f32_rows(const float* input, float* output, std::size_t rows,
                                   std::size_t n, bool normalize = true,
                                   Backend backend = Backend::Auto) noexcept;

[[nodiscard]] inline Status fwht_f32_rows(float* data, std::size_t rows, std::size_t n,
                                          bool normalize = true,
                                          Backend backend = Backend::Auto) noexcept {
    return fwht_f32_rows(data, data, rows, n, normalize, backend);
}

[[nodiscard]] inline Status fwht_f32(const float* input, float* output, std::size_t n,
                                    bool normalize = true, Backend backend = Backend::Auto) noexcept {
    return fwht_f32_rows(input, output, 1, n, normalize, backend);
}

[[nodiscard]] inline Status fwht_f32(float* data, std::size_t n, bool normalize = true,
                                    Backend backend = Backend::Auto) noexcept {
    return fwht_f32_rows(data, data, 1, n, normalize, backend);
}

// Computes H D x with orthonormal H and diagonal signs D.
[[nodiscard]] Status randomized_hadamard_rotate_rows(const float* input, float* output,
                                                    Signs signs, std::size_t rows, std::size_t n,
                                                    Backend backend = Backend::Auto) noexcept;

[[nodiscard]] inline Status randomized_hadamard_rotate_rows(float* data, Signs signs,
                                                           std::size_t rows, std::size_t n,
                                                           Backend backend = Backend::Auto) noexcept {
    return randomized_hadamard_rotate_rows(data, data, signs, rows, n, backend);
}

[[nodiscard]] inline Status randomized_hadamard_rotate(const float* input, float* output,
                                                      Signs signs, std::size_t n,
                                                      Backend backend = Backend::Auto) noexcept {
    return randomized_hadamard_rotate_rows(input, output, signs, 1, n, backend);
}

[[nodiscard]] inline Status randomized_hadamard_rotate(float* data, Signs signs, std::size_t n,
                                                      Backend backend = Backend::Auto) noexcept {
    return randomized_hadamard_rotate_rows(data, data, signs, 1, n, backend);
}

// In-place storage as IEEE binary16 or bfloat16 bits. Arithmetic is always float32.
[[nodiscard]] Status fwht_fp16(std::uint16_t* data, std::size_t n, bool normalize = true,
                               Backend backend = Backend::Auto) noexcept;
[[nodiscard]] Status fwht_bf16(std::uint16_t* data, std::size_t n, bool normalize = true,
                               Backend backend = Backend::Auto) noexcept;
[[nodiscard]] Status randomized_hadamard_rotate_fp16(std::uint16_t* data, Signs signs,
                                                    std::size_t n, Backend backend = Backend::Auto) noexcept;
[[nodiscard]] Status randomized_hadamard_rotate_bf16(std::uint16_t* data, Signs signs,
                                                    std::size_t n, Backend backend = Backend::Auto) noexcept;

} // namespace shw
