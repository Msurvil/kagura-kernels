#pragma once

#include "ortho_lora/lora.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>
#include <string_view>

namespace ortho_lora::detail {

inline void require(bool condition, const char* message) {
    if (!condition) throw std::invalid_argument(message);
}

inline std::size_t multiply(std::size_t a, std::size_t b) {
    if (b && a > std::numeric_limits<std::size_t>::max() / b)
        throw std::overflow_error("matrix or byte count overflow");
    return a * b;
}

inline std::size_t add(std::size_t a, std::size_t b) {
    if (a > std::numeric_limits<std::size_t>::max() - b)
        throw std::overflow_error("size overflow");
    return a + b;
}

inline float narrow(double value) {
    if (!(std::abs(value) <= std::numeric_limits<float>::max()))
        throw std::overflow_error("nonfinite or out-of-range FP32 result");
    return static_cast<float>(value);
}

inline void check_shape(Shape s) {
    require(s.in && s.out && s.rank, "dimensions must be positive");
}

inline void check_layer(const Layer& layer) {
    const auto s = layer.shape;
    check_shape(s);
    require(layer.a.size() == multiply(s.rank, s.in) &&
            layer.b.size() == multiply(s.out, s.rank), "invalid factor lengths");
}

void check_adapter(const Adapter& adapter);

} // namespace ortho_lora::detail
