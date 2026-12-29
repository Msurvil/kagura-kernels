#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>

namespace vnni_table_mxfp8 {

inline constexpr std::size_t kElementsPerScale = 32;
inline constexpr std::size_t kMinimumRowDim = 1280;
inline constexpr std::size_t kMaximumRowDim = 5120;
inline constexpr std::size_t kMaximumBatch = 8;

/** Return true when row_dim and batch satisfy the kernel's supported shape. */
constexpr bool valid_shape(std::size_t row_dim, std::size_t batch) noexcept {
    return row_dim >= kMinimumRowDim && row_dim <= kMaximumRowDim &&
           (row_dim % kElementsPerScale) == 0 && batch >= 1 &&
           batch <= kMaximumBatch;
}

/** Decode one OCP E4M3fn value exactly, including signed zero and NaN. */
constexpr float decode_e4m3fn(std::uint8_t bits) noexcept;

/** Decode one OCP E8M0 scale as a power of two. */
constexpr float decode_e8m0(std::uint8_t bits) noexcept;

/** Convert a binary32 value to BF16 using round-to-nearest, ties-to-even. */
constexpr std::uint16_t float_to_bf16(float value) noexcept;

/** Report whether the current process can safely execute the AVX2/FMA path. */
bool avx2_supported() noexcept;

/** Report AVX-VNNI support (CPUID leaf 7, subleaf 1, EAX bit 4). */
bool avxvnni_supported() noexcept;

/**
 * Dequantize batch rows into row-major binary32 output.
 *
 * packed has batch * row_dim bytes. scales has batch * row_dim / 32 bytes.
 * Invalid shapes or null pointers are ignored. No storage is allocated.
 */
void dequantize_rows(const std::uint8_t* packed, const std::uint8_t* scales,
                    std::size_t row_dim, std::size_t batch,
                    float* output) noexcept;

/** Dequantize batch rows into row-major BF16 output. */
void dequantize_rows_bf16(const std::uint8_t* packed,
                         const std::uint8_t* scales, std::size_t row_dim,
                         std::size_t batch, std::uint16_t* output) noexcept;

/** Explicit scalar reference implementation, useful for verification. */
void dequantize_rows_scalar(const std::uint8_t* packed,
                           const std::uint8_t* scales, std::size_t row_dim,
                           std::size_t batch, float* output) noexcept;

/**
 * Accumulate weighted values selected from each row.
 *
 * For each destination element i, indices[i] selects one column and the
 * result adds sum(weights[m] * row[m][indices[i]]) to output[i]. Existing
 * output values are preserved. indices may repeat. No storage is allocated.
 */
void weighted_gather_add(const std::uint8_t* packed,
                         const std::uint8_t* scales, const float* weights,
                         std::size_t row_dim, std::size_t batch,
                         const std::uint32_t* indices, std::size_t count,
                         float* output) noexcept;

namespace detail {
void dequantize_rows_avx2(const std::uint8_t* packed,
                          const std::uint8_t* scales, std::size_t row_dim,
                          std::size_t batch, float* output) noexcept;
void dequantize_rows_bf16_avx2(const std::uint8_t* packed,
                               const std::uint8_t* scales,
                               std::size_t row_dim, std::size_t batch,
                               std::uint16_t* output) noexcept;
void weighted_gather_add_avx2(const std::uint8_t* packed,
                              const std::uint8_t* scales,
                              const float* weights, std::size_t row_dim,
                              std::size_t batch, const std::uint32_t* indices,
                              std::size_t count, float* output) noexcept;
bool compiled_vnni_probe() noexcept;
}  // namespace detail

namespace constexpr_detail {

constexpr std::uint32_t e4m3fn_bits(std::uint8_t bits) noexcept {
    const std::uint32_t sign = static_cast<std::uint32_t>(bits & 0x80u) << 24;
    const std::uint32_t exponent = (bits >> 3u) & 0x0fu;
    const std::uint32_t mantissa = bits & 0x07u;
    if (exponent == 15u && mantissa == 7u) {
        return sign | 0x7fc00000u;
    }
    if (exponent == 0u) {
        if (mantissa == 0u) {
            return sign;
        }
        std::uint32_t highest = 0;
        std::uint32_t probe = mantissa;
        while (probe > 1u) {
            probe >>= 1u;
            ++highest;
        }
        const std::uint32_t float_exponent = 127u - 9u + highest;
        const std::uint32_t float_mantissa =
            (mantissa - (1u << highest)) << (23u - highest);
        return sign | (float_exponent << 23u) | float_mantissa;
    }
    const std::uint32_t float_exponent = exponent + 120u;
    return sign | (float_exponent << 23u) | (mantissa << 20u);
}

constexpr std::uint32_t e8m0_bits(std::uint8_t bits) noexcept {
    if (bits == 0u) {
        return 0x00400000u;  // 2^-127, the smallest E8M0 scale.
    }
    if (bits == 255u) {
        return 0x7fc00000u;  // E8M0fn reserves 0xff for NaN.
    }
    return static_cast<std::uint32_t>(bits) << 23u;
}

}  // namespace constexpr_detail

constexpr float decode_e4m3fn(std::uint8_t bits) noexcept {
    return std::bit_cast<float>(constexpr_detail::e4m3fn_bits(bits));
}

constexpr float decode_e8m0(std::uint8_t bits) noexcept {
    return std::bit_cast<float>(constexpr_detail::e8m0_bits(bits));
}

constexpr std::uint16_t float_to_bf16(float value) noexcept {
    const std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
    const std::uint32_t rounding = 0x7fffu + ((bits >> 16u) & 1u);
    return static_cast<std::uint16_t>((bits + rounding) >> 16u);
}

}  // namespace vnni_table_mxfp8
