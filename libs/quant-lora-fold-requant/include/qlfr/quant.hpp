#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

namespace qlfr {

enum class Format { mxfp4, mxfp8, q8_0 };
enum class Status {
    ok,
    invalid_format,
    invalid_shape,
    size_mismatch,
    invalid_adapter,
    insufficient_scratch,
    overlap,
    invalid_data,
    unsupported_kernel
};

inline constexpr std::size_t block_size = 32;

[[nodiscard]] constexpr std::size_t block_bytes(Format format) noexcept {
    switch (format) {
    case Format::mxfp4: return 17;
    case Format::mxfp8: return 33;
    case Format::q8_0:  return 34;
    }
    return 0;
}

// Row tails occupy a complete block. Invalid or overflowing shapes return zero.
[[nodiscard]] std::size_t encoded_size(Format format, std::size_t rows,
                                       std::size_t cols) noexcept;

// The FP32 span holds 1..32 values. The byte span holds exactly one block.
[[nodiscard]] Status quantize_block(Format format, std::span<const float> values,
                                    std::span<std::uint8_t> bytes) noexcept;
[[nodiscard]] Status dequantize_block(Format format, std::span<const std::uint8_t> bytes,
                                      std::span<float> values) noexcept;

} // namespace qlfr
