#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>

namespace q80 {

inline constexpr int block_size = 32;

struct Block {
    std::uint16_t d; // IEEE binary16 bits
    std::int8_t qs[block_size];
};

static_assert(sizeof(Block) == 34 && offsetof(Block, qs) == 2);
static_assert(std::numeric_limits<float>::is_iec559 && sizeof(float) == 4);

struct Shape {
    int m;
    int n;
    int k;

    [[nodiscard]] constexpr bool valid() const noexcept {
        if (m < 1 || m > 8 || n < 1 || k < block_size || k % block_size != 0) {
            return false;
        }
        constexpr auto limit = static_cast<std::size_t>(
            (std::numeric_limits<std::ptrdiff_t>::max)());
        const auto row_bytes = static_cast<std::size_t>(k / block_size) * sizeof(Block);
        return static_cast<std::size_t>(n) <= limit / row_bytes &&
               static_cast<std::size_t>(m) <= limit / row_bytes &&
               static_cast<std::size_t>(n) <= limit / sizeof(float) / static_cast<std::size_t>(m);
    }
};

// Exact binary16 to binary32 conversion, including subnormals and signed zero.
[[nodiscard]] constexpr float decode_scale(std::uint16_t bits) noexcept {
    const auto sign = static_cast<std::uint32_t>(bits & 0x8000u) << 16;
    std::uint32_t exponent = (bits >> 10) & 31u;
    std::uint32_t mantissa = bits & 1023u;
    if (exponent == 0) {
        if (mantissa == 0) {
            return std::bit_cast<float>(sign);
        }
        exponent = 113;
        while (mantissa < 1024u) {
            mantissa <<= 1;
            --exponent;
        }
        mantissa -= 1024u;
    } else {
        exponent = exponent == 31 ? 255 : exponent + 112;
    }
    return std::bit_cast<float>(sign | (exponent << 23) | (mantissa << 13));
}

// Pack consecutive rows in groups of 32. Input and output must be disjoint.
// Returns false on invalid sizes, nonfinite input or an unrepresentable scale.
[[nodiscard]] bool quantize(std::span<const float> input, std::span<Block> output) noexcept;

// Row-major Y[M,N] = X[M,K] * W[N,K]^T. K is in elements, never bytes.
// Blocks must have finite scales. Y must not overlap either input.
[[nodiscard]] bool reference(Shape shape, std::span<const Block> weights,
                             std::span<const Block> inputs, std::span<float> output) noexcept;

} // namespace q80
