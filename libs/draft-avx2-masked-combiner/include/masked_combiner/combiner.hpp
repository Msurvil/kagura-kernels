#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>

namespace masked_combiner {

using slot_id_t = std::int32_t;

static_assert(sizeof(float) == sizeof(std::uint32_t));
static_assert(std::numeric_limits<unsigned char>::digits == 8);

/// Convert an IEEE binary32 value to IEEE bfloat16 with round-to-nearest-even.
/// NaNs remain NaNs and are quieted while retaining their sign and high payload bits.
constexpr std::uint16_t float_to_bf16_rne(float value) noexcept {
    const std::uint32_t bits = std::bit_cast<std::uint32_t>(value);
    const std::uint32_t exponent = bits & 0x7f800000u;
    const std::uint32_t fraction = bits & 0x007fffffu;
    if (exponent == 0x7f800000u && fraction != 0u) {
        std::uint16_t high = static_cast<std::uint16_t>(bits >> 16);
        high = static_cast<std::uint16_t>(high | 0x0040u);
        return high;
    }
    const std::uint32_t round = 0x7fffu + ((bits >> 16) & 1u);
    return static_cast<std::uint16_t>((bits + round) >> 16);
}

/// Convert an IEEE bfloat16 bit pattern to binary32 exactly.
constexpr float bf16_to_float(std::uint16_t value) noexcept {
    return std::bit_cast<float>(static_cast<std::uint32_t>(value) << 16);
}

/// AVX2/FMA implementation for binary32 expert rows and binary32 output.
void combine_fp32(const float* base, const slot_id_t* slot_ids, const float* weights,
                  const float* const* src, std::size_t expert_count,
                  std::size_t dimension, float* out) noexcept;

/// AVX2/FMA implementation for bfloat16 expert rows and binary32 output.
void combine_bf16(const float* base, const slot_id_t* slot_ids, const float* weights,
                  const std::uint16_t* const* src, std::size_t expert_count,
                  std::size_t dimension, float* out) noexcept;

/// AVX2/FMA implementation for binary32 expert rows and bfloat16 output.
void combine_fp32_to_bf16(const float* base, const slot_id_t* slot_ids,
                          const float* weights, const float* const* src,
                          std::size_t expert_count, std::size_t dimension,
                          std::uint16_t* out) noexcept;

/// AVX2/FMA implementation for bfloat16 expert rows and bfloat16 output.
void combine_bf16_to_bf16(const float* base, const slot_id_t* slot_ids,
                          const float* weights,
                          const std::uint16_t* const* src,
                          std::size_t expert_count, std::size_t dimension,
                          std::uint16_t* out) noexcept;

/// Scalar FP64-accumulating reference for binary32 rows and binary32 output.
void combine_fp32_scalar(const float* base, const slot_id_t* slot_ids,
                         const float* weights, const float* const* src,
                         std::size_t expert_count, std::size_t dimension,
                         float* out) noexcept;

/// Scalar FP64-accumulating reference for bfloat16 rows and binary32 output.
void combine_bf16_scalar(const float* base, const slot_id_t* slot_ids,
                         const float* weights,
                         const std::uint16_t* const* src,
                         std::size_t expert_count, std::size_t dimension,
                         float* out) noexcept;

/// Scalar FP64-accumulating reference for binary32 rows and bfloat16 output.
void combine_fp32_to_bf16_scalar(const float* base, const slot_id_t* slot_ids,
                                 const float* weights,
                                 const float* const* src,
                                 std::size_t expert_count,
                                 std::size_t dimension,
                                 std::uint16_t* out) noexcept;

/// Scalar FP64-accumulating reference for bfloat16 rows and bfloat16 output.
void combine_bf16_to_bf16_scalar(
    const float* base, const slot_id_t* slot_ids, const float* weights,
    const std::uint16_t* const* src, std::size_t expert_count,
    std::size_t dimension, std::uint16_t* out) noexcept;

}  // namespace masked_combiner
