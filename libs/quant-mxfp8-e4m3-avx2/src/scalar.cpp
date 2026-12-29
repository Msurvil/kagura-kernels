#include "batch.hpp"

#include <algorithm>
#include <bit>

namespace mxfp8::scalar {
namespace {

constexpr double power_of_two(int exponent) noexcept {
    return std::bit_cast<double>(static_cast<std::uint64_t>(exponent + 1023) << 52);
}

constexpr std::uint32_t quiet_nan = 0x7fc00000u;
constexpr std::uint32_t infinity = 0x7f800000u;

constexpr auto decoded = [] {
    std::array<std::uint32_t, 256> bits{};
    for (int c = 0; c < 128; ++c) {
        const int e = c >> 3;
        const int fraction = c & 7;
        const double x = e == 0 ? fraction * 0x1p-9 : (8 + fraction) * power_of_two(e - 10);
        bits[c] = c == 127 ? quiet_nan : std::bit_cast<std::uint32_t>(static_cast<float>(x));
        bits[c + 128] = bits[c] | 0x80000000u;
    }
    return bits;
}();

constexpr auto midpoints = [] {
    std::array<double, 126> limits{};
    for (int i = 0; i < 126; ++i) {
        const double a = std::bit_cast<float>(decoded[i]);
        const double b = std::bit_cast<float>(decoded[i + 1]);
        limits[i] = (a + b) / 2;
    }
    return limits;
}();

// Convert binary32 magnitudes exactly even when denormal inputs are flushed.
double magnitude(std::uint32_t bits) noexcept {
    return bits < 0x00800000u ? bits * 0x1p-149 : std::bit_cast<float>(bits);
}

std::uint8_t nearest(float value, double inverse_scale) noexcept {
    const auto bits = std::bit_cast<std::uint32_t>(value);
    const auto sign = (bits >> 24) & 0x80u;
    const auto mag = bits & 0x7fffffffu;
    if (mag >= infinity) {
        return static_cast<std::uint8_t>(sign | (mag == infinity ? 126u : 127u));
    }

    // Scaling and all halfway points are exact in binary64. The lower
    // endpoint owns the tie precisely when its code is even.
    const double x = magnitude(mag) * inverse_scale;
    int low = 0;
    int high = 126;
    while (low < high) {
        const int mid = (low + high) / 2;
        if (x > midpoints[mid] || (x == midpoints[mid] && (mid & 1))) {
            low = mid + 1;
        } else {
            high = mid;
        }
    }
    return static_cast<std::uint8_t>(sign | low);
}

std::uint8_t choose_scale(InputBlock input) noexcept {
    std::uint32_t peak = 0;
    for (const float x : input) {
        const auto bits = std::bit_cast<std::uint32_t>(x) & 0x7fffffffu;
        if (bits < infinity) {
            peak = std::max(peak, bits);
        }
    }
    if (peak == 0) {
        return unit_scale;
    }
    // Find the binade of the peak, then test its exact upper limit.
    int scale = std::max(0, static_cast<int>(peak >> 23) - 8);
    if (magnitude(peak) > 448 * power_of_two(scale - 127)) {
        ++scale;
    }
    return static_cast<std::uint8_t>(scale);
}

} // namespace

std::uint8_t encode_value(float value, std::uint8_t scale) noexcept {
    return scale == nan_scale ? 0x7f : nearest(value, power_of_two(127 - scale));
}

double decode_value_f64(std::uint8_t code, std::uint8_t scale) noexcept {
    if (scale == nan_scale) {
        return std::bit_cast<float>(quiet_nan);
    }
    return static_cast<double>(std::bit_cast<float>(decoded[code])) * power_of_two(scale - 127);
}

float decode_value(std::uint8_t code, std::uint8_t scale) noexcept {
    if (scale == nan_scale) {
        return std::bit_cast<float>(quiet_nan);
    }
    const auto bits = decoded[code];
    if ((code & 127) == 0 || (code & 127) == 127) {
        return std::bit_cast<float>(bits);
    }
    const auto sign = bits & 0x80000000u;
    const int e = static_cast<int>((bits >> 23) & 255) + scale - 127;
    if (e >= 255) {
        return std::bit_cast<float>(sign | 0x7f7fffffu);
    }
    const auto fraction = bits & 0x007fffffu;
    if (e <= 0) {
        // Minimum nonzero result is 2^-136, exactly representable in FP32.
        return std::bit_cast<float>(sign | ((0x00800000u | fraction) >> (1 - e)));
    }
    return std::bit_cast<float>(sign | (static_cast<std::uint32_t>(e) << 23) | fraction);
}

Block encode_block(InputBlock input, std::uint8_t scale) noexcept {
    Block block;
    block.scale = scale;
    if (scale == nan_scale) {
        block.codes.fill(0x7f);
    } else {
        const double inverse = power_of_two(127 - scale);
        for (std::size_t i = 0; i < block_size; ++i) {
            block.codes[i] = nearest(input[i], inverse);
        }
    }
    return block;
}

Block encode_block(InputBlock input) noexcept {
    return scalar::encode_block(input, choose_scale(input));
}

void decode_block(const Block& input, OutputBlock output) noexcept {
    for (std::size_t i = 0; i < block_size; ++i) {
        output[i] = scalar::decode_value(input.codes[i], input.scale);
    }
}

bool encode(std::span<const float> input, std::span<Block> output) noexcept {
    return detail::encode<scalar::encode_block>(input, output);
}

bool decode(std::span<const Block> input, std::span<float> output) noexcept {
    return detail::decode<scalar::decode_block>(input, output);
}

std::optional<double> dot(std::span<const Block> lhs, std::span<const float> rhs) noexcept {
    if (!detail::matches(lhs.size(), rhs.size())) {
        return std::nullopt;
    }
    double sum = 0;
    for (const auto& a : lhs) {
        for (const auto code : a.codes) {
            sum += static_cast<double>(scalar::decode_value(code, a.scale)) * rhs.front();
            rhs = rhs.subspan(1);
        }
    }
    return sum;
}

std::optional<double> dot(std::span<const Block> lhs, std::span<const Block> rhs) noexcept {
    if (lhs.size() != rhs.size()) {
        return std::nullopt;
    }
    double sum = 0;
    for (std::size_t i = 0; i < lhs.size(); ++i) {
        const Block& a = lhs[i];
        const Block& b = rhs[i];
        for (std::size_t j = 0; j < block_size; ++j) {
            sum += static_cast<double>(scalar::decode_value(a.codes[j], a.scale))
                 * scalar::decode_value(b.codes[j], b.scale);
        }
    }
    return sum;
}

} // namespace mxfp8::scalar
