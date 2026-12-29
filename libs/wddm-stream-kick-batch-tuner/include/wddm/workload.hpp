#pragma once

#include "wddm/tuner.hpp"

#include <bit>
#include <span>

namespace wddm {

// Exactly representable binary32 inputs and biases for the CPU/CUDA parity check.
[[nodiscard]] constexpr float input_value(std::size_t i) noexcept {
    const auto bits = 0x3f800000u | (static_cast<std::uint32_t>(i) & 0x007fffffu);
    return std::bit_cast<float>(bits);
}

[[nodiscard]] constexpr float layer_bias(std::size_t layer) noexcept {
    // Adjacent layers have distinct differences, so replaying an earlier
    // even-sized graph batch changes the result.
    const auto scale = (static_cast<float>(layer) + 1.0f) / 64.0f;
    return scale * scale;
}

inline void reference_layer(std::span<float> data, float bias) noexcept {
    for (auto& value : data) value = bias - value;
}

inline void reference(std::span<float> data, std::size_t layers = layer_count) noexcept {
    for (std::size_t i = 0; i < layers; ++i) reference_layer(data, layer_bias(i));
}

} // namespace wddm
