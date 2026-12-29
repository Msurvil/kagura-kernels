// SPDX-License-Identifier: MIT
#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <span>

namespace mxfp4 {

inline constexpr std::size_t block_size = 32;
inline constexpr std::size_t max_tokens = 8;

// Serialized row-major weights. Element 2*k occupies the low nibble of data[k].
struct Block {
    std::uint8_t exponent;
    std::uint8_t data[16];
};
static_assert(sizeof(Block) == 17 && alignof(Block) == 1);

// Quantized activations are block-major, then token-major. Within a block,
// lanes 0..15 are the even elements and lanes 16..31 are the odd elements.
struct Q8 {
    float scale;
    std::int8_t lanes[32];
};

struct Shape {
    std::size_t hidden;
    std::size_t intermediate;
    std::size_t tokens;
};

struct Expert {
    std::span<const Block> gate;
    std::span<const Block> up;
    std::span<const Block> down;
};

enum class Backend { automatic, scalar, avx2, vnni };
enum class Rows { one, two };
struct Options {
    Backend backend = Backend::automatic;
    Rows rows = Rows::two;
};

enum class Status { ok, invalid_argument, short_buffer, unsupported_backend };

[[nodiscard]] Backend best_backend() noexcept;
[[nodiscard]] bool available(Backend backend) noexcept;

[[nodiscard]] constexpr std::size_t blocks(std::size_t width) noexcept {
    return width / block_size + (width % block_size != 0);
}

// E8M0 has no zero. Exponent 0 is 2^-127 and 255 denotes NaN.
[[nodiscard]] constexpr float e8m0(std::uint8_t e) noexcept {
    return std::bit_cast<float>(e == 0 ? 0x00400000u : e == 255 ? 0x7fc00000u
                                                              : std::uint32_t{e} << 23);
}

[[nodiscard]] constexpr float e2m1(std::uint8_t code) noexcept {
    constexpr float values[]{0, 0.5f, 1, 1.5f, 2, 3, 4, 6};
    return (code & 8) ? -values[code & 7] : values[code & 7];
}

// Float inputs and outputs are contiguous, token-major. Buffers must be
// disjoint. The last Q8 block is zero padded, so weight padding is ignored.
[[nodiscard]] Status quantize(std::size_t width, std::size_t tokens,
                              std::span<const float> input, std::span<Q8> output) noexcept;

// output = weights * input, for each token. Input has blocks(width)*tokens Q8s.
[[nodiscard]] Status project(std::size_t rows, std::size_t width, std::size_t tokens,
                             std::span<const Block> weights, std::span<const Q8> input,
                             std::span<float> output, Options options = {}) noexcept;

// scratch needs blocks(intermediate)*tokens Q8s. The pre-quantized input
// can be shared by multiple experts. Output has hidden*tokens floats.
[[nodiscard]] Status fused_q8(Shape shape, Expert weights, std::span<const Q8> input,
                              std::span<Q8> scratch, std::span<float> output,
                              Options options = {}) noexcept;

// Convenience entry point. Scratch also holds blocks(hidden)*tokens input Q8s.
[[nodiscard]] Status fused(Shape shape, Expert weights, std::span<const float> input,
                           std::span<Q8> scratch, std::span<float> output,
                           Options options = {}) noexcept;

} // namespace mxfp4
