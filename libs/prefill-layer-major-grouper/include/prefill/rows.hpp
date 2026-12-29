#pragma once

#include "prefill/grouper.hpp"

#include <bit>

namespace prefill {

struct BFloat16 {
    std::uint16_t bits;

    [[nodiscard]] constexpr float to_float() const noexcept {
        return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16);
    }

    // Round to nearest, ties to even. Preserve the sign and high payload
    // of NaNs and force a quiet bit even if the payload was entirely low.
    [[nodiscard]] static constexpr BFloat16 from_float(float value) noexcept {
        auto word = std::bit_cast<std::uint32_t>(value);
        if ((word & 0x7fffffffu) > 0x7f800000u) {
            return {static_cast<std::uint16_t>((word >> 16) | 0x40u)};
        }
        word += 0x7fffu + ((word >> 16) & 1u);
        return {static_cast<std::uint16_t>(word >> 16)};
    }

    bool operator==(const BFloat16&) const = default;
};

enum class Kernel { automatic, scalar };
[[nodiscard]] bool avx2_fma_available() noexcept;

// Rows are dense with 'width' elements. All input and output ranges must
// be disjoint. The buckets must be an unchanged view returned by group().
// gather expands [tokens, width] to [routes, width] in CSR order.
[[nodiscard]] Status gather(const Buckets&, std::size_t width, std::span<const float> tokens,
                            std::span<float> grouped, Kernel = Kernel::automatic) noexcept;
[[nodiscard]] Status gather(const Buckets&, std::size_t width, std::span<const BFloat16> tokens,
                            std::span<BFloat16> grouped, Kernel = Kernel::automatic) noexcept;

// Undo only the permutation, writing [tokens, top_k, width] in router order.
[[nodiscard]] Status restore_slots(const Buckets&, std::size_t width,
                                   std::span<const float> grouped, std::span<float> slots,
                                   Kernel = Kernel::automatic) noexcept;
[[nodiscard]] Status restore_slots(const Buckets&, std::size_t width,
                                   std::span<const BFloat16> grouped, std::span<BFloat16> slots,
                                   Kernel = Kernel::automatic) noexcept;

// Accumulate into the existing FP32 token rows in increasing CSR position.
[[nodiscard]] Status scatter_add(const Buckets&, std::size_t width,
                                 std::span<const float> grouped, std::span<float> tokens,
                                 Kernel = Kernel::automatic) noexcept;
[[nodiscard]] Status scatter_add(const Buckets&, std::size_t width,
                                 std::span<const BFloat16> grouped, std::span<float> tokens,
                                 Kernel = Kernel::automatic) noexcept;

} // namespace prefill
