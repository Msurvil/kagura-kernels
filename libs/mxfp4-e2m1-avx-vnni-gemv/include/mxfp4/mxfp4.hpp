// SPDX-License-Identifier: MIT
#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>

namespace mxfp4 {

inline constexpr std::size_t block_size = 32;
inline constexpr std::size_t max_tokens = 8;

// qs[j] holds element j in its low nibble and j + 16 in its high nibble.
struct BlockMXFP4 {
    std::uint8_t e8m0;
    std::uint8_t qs[16];
};
static_assert(sizeof(BlockMXFP4) == 17 && alignof(BlockMXFP4) == 1);
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);

inline constexpr std::int8_t e2m1_x2[16] = {
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12
};

[[nodiscard]] constexpr float e8m0_scale(std::uint8_t e) noexcept {
    if (e == 0) return std::bit_cast<float>(std::uint32_t{0x00400000});
    if (e == 255) return std::numeric_limits<float>::quiet_NaN();
    return std::bit_cast<float>(std::uint32_t{e} << 23);
}

enum class Backend { Auto, Scalar, AVX2, AVX_VNNI };
enum class Status { ok, invalid_argument, insufficient_scratch, unsupported_backend };

[[nodiscard]] Backend best_backend() noexcept;
[[nodiscard]] bool supported(Backend backend) noexcept;

// Logical shape [rows, cols]. Each row starts stride_blocks blocks after the last.
struct MatrixView {
    std::span<const BlockMXFP4> blocks;
    std::size_t rows{}, cols{}, stride_blocks{};
    [[nodiscard]] bool valid() const noexcept;
};

struct Mxfp4ExpertView {
    std::size_t H{}, I{};
    MatrixView gate, up, down;
    [[nodiscard]] bool valid() const noexcept;
};

// Token-major [M, features] with strides measured in floats.
struct InputView {
    std::span<const float> values;
    std::size_t stride{};
};
struct OutputView {
    std::span<float> values;
    std::size_t stride{};
};

// Worst case over backends, including alignment. Zero denotes invalid size.
[[nodiscard]] std::size_t gemv_scratch_bytes(std::size_t K,
                                             std::size_t max_M = max_tokens) noexcept;
[[nodiscard]] std::size_t scratch_bytes(std::size_t H, std::size_t I,
                                        std::size_t max_M = max_tokens) noexcept;

// Caller owns the buffers. Writable regions must be disjoint from each other
// and all read-only regions. Scalar and AVX2 GEMV accept empty scratch.
[[nodiscard]] Status gemv(MatrixView w, std::size_t M, InputView x, OutputView y,
                          std::span<std::byte> scratch, Backend backend = Backend::Auto) noexcept;
[[nodiscard]] Status forward(const Mxfp4ExpertView& expert, std::size_t M, InputView x,
                             OutputView y, std::span<std::byte> scratch,
                             Backend backend = Backend::Auto) noexcept;

} // namespace mxfp4
