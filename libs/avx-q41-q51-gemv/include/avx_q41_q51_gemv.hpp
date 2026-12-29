// SPDX-License-Identifier: MIT
#pragma once

#include <cstddef>
#include <cstdint>

namespace qgemv {

inline constexpr std::size_t QK = 32;
inline constexpr std::size_t max_batch = 16;

// Binary16 d and m. The low nibbles hold elements 0..15, high nibbles 16..31.
struct BlockQ4_1 {
    std::uint16_t d, m;
    std::uint8_t qs[16];
};

struct BlockQ5_1 {
    std::uint16_t d, m;
    std::uint8_t qh[4];  // Bit (i % 8) of byte (i / 8) is bit 4 of element i.
    std::uint8_t qs[16];
};

// Transient activation scratch. Both statistics are FP32, s = d * sum(qs).
struct BlockQ8_1 {
    float d, s;
    std::int8_t qs[QK];
};

static_assert(sizeof(BlockQ4_1) == 20 && offsetof(BlockQ4_1, m) == 2 &&
              offsetof(BlockQ4_1, qs) == 4);
static_assert(sizeof(BlockQ5_1) == 24 && offsetof(BlockQ5_1, m) == 2 &&
              offsetof(BlockQ5_1, qh) == 4 && offsetof(BlockQ5_1, qs) == 8);
static_assert(sizeof(BlockQ8_1) == 40 && offsetof(BlockQ8_1, qs) == 8);

enum class Backend { Auto, Scalar, AVX2, AVX_VNNI };

[[nodiscard]] Backend best_backend() noexcept;
[[nodiscard]] bool is_supported(Backend backend) noexcept;
[[nodiscard]] const char* backend_name(Backend backend) noexcept;

[[nodiscard]] float half_to_float(std::uint16_t value) noexcept;
[[nodiscard]] std::uint16_t float_to_half(float value) noexcept;

// count is in scalar elements, positive and divisible by QK. Buffers must be
// disjoint and sized by the caller. Invalid shapes or unavailable backends
// return false before writing any output.
[[nodiscard]] bool quantize_q4_1(const float* src, BlockQ4_1* dst, std::size_t count = QK) noexcept;
[[nodiscard]] bool quantize_q5_1(const float* src, BlockQ5_1* dst, std::size_t count = QK) noexcept;
[[nodiscard]] bool quantize_q8_1(const float* src, BlockQ8_1* dst, std::size_t count = QK,
                                 Backend backend = Backend::Auto) noexcept;

[[nodiscard]] bool dequantize(const BlockQ4_1* src, float* dst, std::size_t count = QK) noexcept;
[[nodiscard]] bool dequantize(const BlockQ5_1* src, float* dst, std::size_t count = QK) noexcept;
[[nodiscard]] bool dequantize(const BlockQ8_1* src, float* dst, std::size_t count = QK) noexcept;

// Row-major Y[M,N] = X[M,K] * W[N,K]^T. M=1 is GEMV. X and W have K/QK
// consecutive blocks per row. No alignment beyond the block types is required.
[[nodiscard]] bool gemm(const BlockQ4_1* w, const BlockQ8_1* x, float* y,
                        std::size_t n, std::size_t k, std::size_t m = 1,
                        Backend backend = Backend::Auto) noexcept;
[[nodiscard]] bool gemm(const BlockQ5_1* w, const BlockQ8_1* x, float* y,
                        std::size_t n, std::size_t k, std::size_t m = 1,
                        Backend backend = Backend::Auto) noexcept;

template<class Weight>
[[nodiscard]] inline bool gemv(const Weight* w, const BlockQ8_1* x, float* y,
                               std::size_t n, std::size_t k,
                               Backend backend = Backend::Auto) noexcept {
    return gemm(w, x, y, n, k, 1, backend);
}

}  // namespace qgemv
