// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

namespace iq4nl {

inline constexpr std::size_t QK = 32;
inline constexpr std::int8_t kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

struct BlockIQ4NL {
    std::uint16_t d;       // IEEE binary16 bits, possibly negative
    std::uint8_t qs[16];   // low nibble i, high nibble i + 16
};

struct BlockQ8_0 {
    std::uint16_t d;
    std::int8_t qs[QK];
};

static_assert(sizeof(BlockIQ4NL) == 18 && offsetof(BlockIQ4NL, qs) == 2);
static_assert(sizeof(BlockQ8_0) == 34 && offsetof(BlockQ8_0, qs) == 2);

struct MatrixViewIQ4NL {
    std::span<const BlockIQ4NL> blocks;
    std::size_t rows;
    std::size_t cols;      // multiple of QK, blocks are contiguous by row
};

enum class Backend { Auto, Scalar, AVX2, AVX_VNNI };

[[nodiscard]] bool available(Backend backend) noexcept;
[[nodiscard]] Backend best_backend() noexcept;

[[nodiscard]] std::uint16_t float_to_fp16(float value) noexcept;
[[nodiscard]] float fp16_to_float(std::uint16_t bits) noexcept;

// Quantization accepts finite input, in complete blocks of QK values.
// All output and scratch spans may have spare capacity. Buffers must be disjoint.
[[nodiscard]] bool quantize_iq4nl(std::span<const float> src,
                                  std::span<BlockIQ4NL> dst) noexcept;
[[nodiscard]] bool quantize_q8_0(std::span<const float> src,
                                 std::span<BlockQ8_0> dst) noexcept;
[[nodiscard]] bool dequantize_iq4nl(std::span<const BlockIQ4NL> src,
                                    std::span<float> dst) noexcept;
[[nodiscard]] bool dequantize_q8_0(std::span<const BlockQ8_0> src,
                                   std::span<float> dst) noexcept;

// Y[m, rows] = X[m, cols] * W[rows, cols]^T. All arrays are row-major.
// Returns false on invalid dimensions, short buffers or unsupported backends.
[[nodiscard]] bool gemm(MatrixViewIQ4NL w, std::span<const BlockQ8_0> x,
                        std::size_t m, std::span<float> y,
                        Backend backend = Backend::Auto) noexcept;

// Float input uses caller-owned scratch for m * (cols / QK) blocks.
[[nodiscard]] bool gemm(MatrixViewIQ4NL w, std::span<const float> x,
                        std::size_t m, std::span<float> y,
                        std::span<BlockQ8_0> scratch,
                        Backend backend = Backend::Auto) noexcept;

[[nodiscard]] inline bool gemv(MatrixViewIQ4NL w, std::span<const BlockQ8_0> x,
                               std::span<float> y, Backend backend = Backend::Auto) noexcept {
    return gemm(w, x, 1, y, backend);
}

[[nodiscard]] inline bool gemv(MatrixViewIQ4NL w, std::span<const float> x,
                               std::span<float> y, std::span<BlockQ8_0> scratch,
                               Backend backend = Backend::Auto) noexcept {
    return gemm(w, x, 1, y, scratch, backend);
}

// Independent FP32 oracle. Pass dequantized Q8_0 input to check kernel error.
[[nodiscard]] bool gemm_reference(MatrixViewIQ4NL w, std::span<const float> x,
                                  std::size_t m, std::span<float> y) noexcept;

} // namespace iq4nl
