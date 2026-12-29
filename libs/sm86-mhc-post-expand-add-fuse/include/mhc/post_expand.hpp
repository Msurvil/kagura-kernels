#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>

namespace mhc {

inline constexpr int hidden = 5120;
inline constexpr int streams = 4;
inline constexpr int max_tokens = 8;

static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);

// Storage compatible with CUDA BF16. Conversion rounds to nearest, ties to even.
struct bf16 {
    std::uint16_t bits;

    [[nodiscard]] static constexpr bf16 from_float(float value) noexcept {
        const auto word = std::bit_cast<std::uint32_t>(value);
        if ((word & 0x7fffffffU) > 0x7f800000U) {
            return {0x7fffU}; // CUDA canonical NaN
        }
        const auto rounded = word + 0x7fffU + ((word >> 16) & 1U);
        return {static_cast<std::uint16_t>(rounded >> 16)};
    }

    [[nodiscard]] constexpr float to_float() const noexcept {
        return std::bit_cast<float>(static_cast<std::uint32_t>(bits) << 16);
    }

    friend constexpr bool operator==(bf16, bf16) = default;
};
static_assert(sizeof(bf16) == 2);

// All views are contiguous, row-major, on the same device (or all on the host).
// Output may start at residual.data(). Other writable regions must be disjoint.
struct Operation {
    int m{};
    std::span<const bf16> residual; // [m, 4, 5120]
    std::span<const bf16> routed;   // [m, 5120]
    std::span<const bf16> shared;   // [m, 5120]
    std::span<const float> post;    // [m, 4]
    std::span<bf16> output;         // [m, 4, 5120]
    std::span<const float> mix{};   // [m, output stream, input stream], empty if pre-mixed
};

struct Scratch {
    std::span<bf16> sum;      // [m, 5120]
    std::span<bf16> expanded; // [m, 4, 5120]
};

// Return false without writing on invalid shape or overlap. No allocations.
[[nodiscard]] bool fused(const Operation& op) noexcept;
[[nodiscard]] bool split(const Operation& op, Scratch scratch) noexcept;

} // namespace mhc
