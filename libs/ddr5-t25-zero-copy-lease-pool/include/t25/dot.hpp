// SPDX-License-Identifier: MIT
#pragma once

#include <cstdint>
#include <optional>
#include <span>

namespace t25 {

enum class dot_backend { scalar, avx2, avx_vnni };

[[nodiscard]] dot_backend active_dot_backend() noexcept;

// Integer dot product on a quantized row, including unaligned views. Returns
// nullopt for unequal lengths or lengths exceeding the safe int64_t bound.
[[nodiscard]] std::optional<std::int64_t>
dot_u8s8(std::span<const std::uint8_t> activations,
         std::span<const std::int8_t> weights) noexcept;

} // namespace t25
