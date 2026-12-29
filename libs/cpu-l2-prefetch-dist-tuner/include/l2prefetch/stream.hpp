#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string_view>

namespace l2prefetch {

inline constexpr std::array<std::size_t, 5> block_strides{17, 50, 66, 82, 144};
inline constexpr std::array<unsigned, 8> distances{0, 2, 4, 8, 12, 16, 24, 32};

enum class Hint : std::uint8_t { none, t0, t1, nta };

struct Setting {
    Hint hint = Hint::none;
    unsigned dist_blocks = 0;
    constexpr bool operator==(const Setting&) const noexcept = default;
};

constexpr std::string_view hint_name(Hint hint) noexcept {
    switch (hint) {
    case Hint::none: return "NONE";
    case Hint::t0:   return "T0";
    case Hint::t1:   return "T1";
    case Hint::nta:  return "NTA";
    }
    return {};
}

// NONE ignores distance. A real hint at distance zero targets the current data.
inline constexpr auto candidates = [] {
    std::array<Setting, 1 + 3 * distances.size()> settings{};
    std::size_t i = 1;
    for (auto distance : distances) {
        for (auto hint : {Hint::t0, Hint::t1, Hint::nta}) {
            settings[i++] = {hint, distance};
        }
    }
    return settings;
}();

constexpr std::size_t stride_index(std::size_t stride) {
    for (std::size_t i = 0; i < block_strides.size(); ++i) {
        if (block_strides[i] == stride) {
            return i;
        }
    }
    throw std::invalid_argument("unsupported block stride");
}

inline constexpr std::size_t line_bytes = 64;

// Split off the whole lines first so even the largest size_t cannot overflow.
constexpr std::size_t lines_per_block(std::size_t offset, std::size_t stride) noexcept {
    if (stride == 0) {
        return 0;
    }
    const auto partial = offset % line_bytes + stride % line_bytes;
    return stride / line_bytes + (partial + line_bytes - 1) / line_bytes;
}

struct LinePattern {
    std::size_t period = 0;
    std::size_t crossing_blocks = 0;
    std::size_t line_touches = 0;

    constexpr double crossing_rate() const noexcept {
        return static_cast<double>(crossing_blocks) / static_cast<double>(period);
    }
    constexpr double mean_lines() const noexcept {
        return static_cast<double>(line_touches) / static_cast<double>(period);
    }
};

// Count each block's touches separately, including lines shared by neighbors.
constexpr LinePattern line_pattern(std::size_t stride, std::size_t base_offset = 0) {
    (void)stride_index(stride);
    LinePattern pattern{line_bytes / std::gcd(line_bytes, stride)};
    for (std::size_t i = 0; i < pattern.period; ++i) {
        const auto lines = lines_per_block(base_offset % line_bytes + i * stride, stride);
        pattern.crossing_blocks += lines > 1;
        pattern.line_touches += lines;
    }
    return pattern;
}

bool avx2_available() noexcept;

// Sum all unsigned bytes modulo 2^64. Input must contain only complete blocks.
std::uint64_t stream(std::span<const std::byte> data, std::size_t stride,
                     Setting setting = {});

} // namespace l2prefetch
