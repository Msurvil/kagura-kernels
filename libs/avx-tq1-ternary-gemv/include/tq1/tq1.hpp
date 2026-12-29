// SPDX-License-Identifier: MIT
#pragma once

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace tq1 {

inline constexpr std::size_t block_size = 256;
inline constexpr std::size_t max_batch = 16;

struct BlockTQ1 {
    std::uint8_t qs[52];
    std::uint16_t d;  // IEEE binary16 bits, native byte order
};
static_assert(sizeof(BlockTQ1) == 54 && offsetof(BlockTQ1, d) == 52);
static_assert(std::is_trivially_copyable_v<BlockTQ1>);

struct BlockQ8 {
    std::int8_t qs[block_size];  // full signed range, in logical order
    float d;
};

using TritGroup = std::array<std::int8_t, 5>;

// Each trit must be -1, 0 or 1. The first trit is least significant.
[[nodiscard]] constexpr std::uint8_t pack5(const TritGroup& trits) noexcept {
    int code = 0;
    for (std::size_t i = trits.size(); i != 0; --i)
        code = 3 * code + (trits[i - 1] + 1);
    return static_cast<std::uint8_t>(code);
}

// Valid codes are 0..242.
[[nodiscard]] constexpr TritGroup unpack5(std::uint8_t code) noexcept {
    TritGroup trits{};
    for (auto& t : trits) {
        t = static_cast<std::int8_t>(code % 3 - 1);
        code /= 3;
    }
    return trits;
}

[[nodiscard]] std::uint16_t float_to_fp16(float value) noexcept;

// Inline the scale conversion used once per block by every kernel.
[[nodiscard]] constexpr float fp16_to_float(std::uint16_t bits) noexcept {
    const auto sign = static_cast<std::uint32_t>(bits & 0x8000u) << 16;
    const auto mag = static_cast<std::uint32_t>(bits & 0x7fffu);
    if (mag < 0x400u) {
        const float x = static_cast<float>(mag) * 0x1p-24f;
        return sign ? -x : x;
    }
    const auto bias = mag < 0x7c00u ? 0x38000000u : 0x70000000u;
    return std::bit_cast<float>(sign | ((mag << 13) + bias));
}

// Single block. The 256 trits are in logical order and must be in {-1,0,1}.
void pack_tq1(const std::int8_t* trits, BlockTQ1& dst, float scale = 1.0f) noexcept;
void unpack_tq1(const BlockTQ1& src, std::int8_t* trits) noexcept;

// Each block corresponds to 256 floats. Use finite inputs and disjoint buffers.
void quantize_fp32_to_tq1(const float* src, BlockTQ1* dst, std::size_t blocks = 1) noexcept;
void dequantize_tq1_to_fp32(const BlockTQ1* src, float* dst, std::size_t blocks = 1) noexcept;

enum class Backend { Auto, Scalar, AVX2, AVXVNNI };
[[nodiscard]] Backend best_backend() noexcept;
[[nodiscard]] bool backend_available(Backend backend) noexcept;
[[nodiscard]] const char* backend_name(Backend backend) noexcept;

// Row-major Y[M,N] = X[M,K] * transpose(W[N,K]). Rows of W and X contain
// K/256 blocks. Output must not alias either input. Returns false without
// writing on invalid dimensions, null buffers or an unavailable backend.
[[nodiscard]] bool gemv_tq1_q8(const BlockTQ1* weights, const BlockQ8* activations,
                               float* output, std::size_t m, std::size_t n, std::size_t k,
                               Backend backend = Backend::Auto) noexcept;

}  // namespace tq1
