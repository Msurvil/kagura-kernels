// SPDX-License-Identifier: MIT
#pragma once

#include <vbs/primitives.hpp>

namespace vbs {

enum class DeltaMode { Monotonic, ZigZag };

// Both spans must have the same length. Monotonic input starts at or above
// previous. ZigZag uses modulo-2^32 differences to cover all int32_t pairs.
[[nodiscard]] bool delta_encode(std::span<const std::int32_t> values,
                                std::span<std::uint32_t> deltas,
                                DeltaMode mode = DeltaMode::ZigZag,
                                std::int32_t previous = 0) noexcept;
[[nodiscard]] bool delta_decode(std::span<const std::uint32_t> deltas,
                                std::span<std::int32_t> values,
                                DeltaMode mode = DeltaMode::ZigZag,
                                std::int32_t previous = 0) noexcept;

enum class Backend { Auto, Scalar, AVX2 };

class BitPack128 {
public:
    static constexpr std::size_t count = 128;
    using Input = std::span<const std::uint32_t, count>;
    using Output = std::span<std::uint32_t, count>;

    struct Frame {
        std::uint32_t base;
        unsigned width;
    };

    [[nodiscard]] static bool avx2_available() noexcept;
    [[nodiscard]] static unsigned bit_width(Input values) noexcept;
    // Precondition: width is in [0, 32].
    [[nodiscard]] static constexpr std::size_t packed_size(unsigned width) noexcept {
        return 16u * width;
    }

    // Computes width and writes exactly packed_size(width) bytes on success.
    // An explicitly requested but unavailable AVX2 backend fails safely.
    [[nodiscard]] static bool pack(Input values, std::span<std::uint8_t> dst,
                                   unsigned& width, Backend backend = Backend::Auto) noexcept;
    [[nodiscard]] static bool unpack(std::span<const std::uint8_t> src, unsigned width,
                                     Output values, Backend backend = Backend::Auto) noexcept;

    // Store the minimum and width separately from the packed offsets.
    [[nodiscard]] static bool pack_frame(Input values, std::span<std::uint8_t> dst,
                                         Frame& frame, Backend backend = Backend::Auto) noexcept;
    [[nodiscard]] static bool unpack_frame(std::span<const std::uint8_t> src, Frame frame,
                                           Output values, Backend backend = Backend::Auto) noexcept;
};

// Bound includes the count header. Returns zero if the bound overflows size_t.
[[nodiscard]] std::size_t token_bound(std::size_t count) noexcept;
// Returns bytes written, or zero for insufficient capacity.
[[nodiscard]] std::size_t encode_tokens(std::span<const std::int32_t> tokens,
                                        std::span<std::uint8_t> dst) noexcept;
// Requires an exact count and a complete stream, with no trailing data.
[[nodiscard]] bool decode_tokens(std::span<const std::uint8_t> src,
                                 std::span<std::int32_t> tokens) noexcept;

} // namespace vbs
