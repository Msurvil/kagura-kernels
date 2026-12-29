#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace kvcal {

enum class Format : std::uint8_t {
    i8_symmetric = 1, i8_asymmetric, u4_symmetric, u4_asymmetric, e4m3
};

// A group never crosses a head boundary. The last group can be shorter.
struct Spec {
    std::uint32_t layer;
    std::uint32_t heads;
    std::uint32_t channels;
    std::uint32_t group_size;
    Format format;

    std::size_t elements_per_token() const;
    std::size_t groups_per_head() const;
    std::size_t scales_per_token() const;
    std::size_t bytes_per_token() const;
    bool operator==(const Spec&) const = default;
};

struct Scale {
    float step = 1;
    std::int32_t zero_point = 0;
    bool operator==(const Scale&) const = default;
};

struct ScaleTable {
    Spec spec;
    std::vector<Scale> scales;
    bool operator==(const ScaleTable&) const = default;
};

// E4M3 with bias 7, finite maximum 448, and NaN codes 0x7f and 0xff.
std::uint8_t encode_e4m3(float value) noexcept;
float decode_e4m3(std::uint8_t code) noexcept;

// Use one set of [H,G] scales shared across T, or [T,H,G] scales.
// Buffers must be disjoint. Four-bit rows start on byte boundaries.
void quantize(Spec spec, std::span<const float> input, std::span<const Scale> scales,
              std::span<std::uint8_t> bytes);
void dequantize(Spec spec, std::span<const std::uint8_t> bytes, std::span<const Scale> scales,
                std::span<float> output);

} // namespace kvcal
