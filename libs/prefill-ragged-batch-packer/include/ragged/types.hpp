#pragma once

#include <cstdint>
#include <span>

namespace ragged {

using index = std::int32_t;
using bf16 = std::uint16_t;
using fp8_e4m3 = std::uint8_t;

enum class status {
    ok,
    invalid_length,
    invalid_offsets,
    invalid_shape,
    overflow,
    buffer_too_short,
    invalid_scale,
    unsupported_backend
};

enum class backend { automatic, scalar, avx2 };

struct options {
    backend engine = backend::automatic;
    float scale = 1.0f;
    std::span<const float> row_scales{}; // Overrides scale, indexed by packed token.
};

[[nodiscard]] bool avx2_available() noexcept;

// The conversion primitives operate on unscaled values.
[[nodiscard]] bf16 to_bf16(float value) noexcept;
[[nodiscard]] float from_bf16(bf16 bits) noexcept;
[[nodiscard]] fp8_e4m3 to_fp8(float value) noexcept;
[[nodiscard]] float from_fp8(fp8_e4m3 bits) noexcept;

} // namespace ragged
