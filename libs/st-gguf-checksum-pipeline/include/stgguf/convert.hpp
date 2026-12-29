#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string_view>

namespace stgguf {
enum class DType : std::uint8_t { f32, f16, bf16, i8, u8, mxfp8, q8_0 };
enum class Target : std::uint8_t { preserve, f16, mxfp8, q8_0 };

[[nodiscard]] std::string_view name(DType type);
[[nodiscard]] std::uint64_t byte_count(DType type, std::uint64_t elements);
[[nodiscard]] std::uint16_t to_half(float value) noexcept;

// Convert entire little-endian elements or 32-element blocks into a disjoint span.
// Only F32 and BF16 sources and conversion targets other than preserve are accepted.
[[nodiscard]] std::size_t convert_chunk(DType source, Target target,
                                      std::span<const std::uint8_t> input,
                                      std::span<std::uint8_t> output);
} // namespace stgguf
