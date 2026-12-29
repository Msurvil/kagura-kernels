#pragma once

#include "kvcal/quant.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace kvcal::detail {

static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);

inline void require(bool condition, const char* message) {
    if (!condition) throw std::invalid_argument(message);
}

inline std::size_t product(std::size_t a, std::size_t b) {
    if (b && a > std::numeric_limits<std::size_t>::max() / b)
        throw std::overflow_error("shape overflows size_t");
    return a * b;
}

inline void check_input(std::span<const float> input) {
    for (const auto x : input)
        require(std::isfinite(x), "tensor must be finite");
}

inline bool packed(Format f) {
    return f == Format::u4_symmetric || f == Format::u4_asymmetric;
}

inline bool asymmetric(Format f) {
    return f == Format::i8_asymmetric || f == Format::u4_asymmetric;
}

inline int default_zero(Format f) {
    return f == Format::u4_symmetric ? 8 : 0;
}

inline void check_scales(Format f, std::span<const Scale> scales) {
    for (const auto& scale : scales) {
        require(scale.step > 0 && std::isfinite(scale.step), "invalid scale step");
        const auto z = scale.zero_point;
        if (f == Format::u4_asymmetric) require(z >= 0 && z <= 15, "invalid U4 zero point");
        else if (f == Format::i8_asymmetric) require(z >= -128 && z <= 127, "invalid I8 zero point");
        else require(z == default_zero(f), "unexpected zero point");
    }
}

inline float bounded(double x) {
    constexpr double limit = std::numeric_limits<float>::max();
    return static_cast<float>(std::clamp(x, -limit, limit));
}

// Use double for range subtraction and normalization, including subnormal steps.
inline Scale make_scale(Format f, float minimum, float maximum, float alpha = 1) {
    const double lo = std::min(0.0, static_cast<double>(minimum)) * alpha;
    const double hi = std::max(0.0, static_cast<double>(maximum)) * alpha;
    if (lo == hi) return {1, default_zero(f)};
    constexpr double least = std::numeric_limits<float>::denorm_min();
    if (asymmetric(f)) {
        const int low_code = packed(f) ? 0 : -128;
        const double width = packed(f) ? 15 : 255;
        const auto step = static_cast<float>(std::max(least, (hi - lo) / width));
        const auto offset = static_cast<int>(std::round(-lo / step));
        return {step, low_code + std::min(offset, static_cast<int>(width))};
    }
    const int limit = f == Format::e4m3 ? 448 : (packed(f) ? 7 : 127);
    return {static_cast<float>(std::max(least, std::max(-lo, hi) / limit)), default_zero(f)};
}

inline std::uint8_t encode(float x, Format f, Scale scale) {
    const double y = static_cast<double>(x) / scale.step;
    if (f == Format::e4m3) return encode_e4m3(bounded(y));
    const double code = std::round(y) + scale.zero_point;
    const double lo = packed(f) ? (asymmetric(f) ? 0 : 1) : (asymmetric(f) ? -128 : -127);
    const double hi = packed(f) ? 15 : 127;
    return static_cast<std::uint8_t>(static_cast<int>(std::clamp(code, lo, hi)));
}

inline int signed_byte(std::uint8_t code) {
    return code < 128 ? code : static_cast<int>(code) - 256;
}

inline float decode(std::uint8_t code, Format f, Scale scale) {
    const double raw = f == Format::e4m3 ? static_cast<double>(decode_e4m3(code))
                                        : (packed(f) ? static_cast<int>(code) : signed_byte(code));
    return bounded((raw - scale.zero_point) * scale.step);
}

} // namespace kvcal::detail
