#pragma once

#include <adamw8/adamw.hpp>
#include <algorithm>
#include <cmath>
#include <cstring>

namespace adamw8::detail {

using Byte = std::uint8_t;
constexpr std::size_t max_block = 2048;
constexpr std::size_t group = 64;
constexpr std::size_t packed = 60;
static_assert(sizeof(float) == group - packed);

struct Layout {
    std::size_t offset, count, groups;

    Layout(std::size_t n, std::size_t width, std::size_t index) noexcept {
        const auto first = index * width;
        const auto left = n - first;
        count = std::min(width, left);
        // A short final block borrows four bytes from a second packed group
        // in its predecessor. Its scale still belongs to the final block.
        offset = first - ((first && left < group) ? sizeof(float) : 0);
        groups = (count >= group ? 1u : 0u) + (left > width && left - width < group ? 1u : 0u);
    }
};

struct Block {
    Byte* m;
    Byte* v;
    Layout layout;
    Mapping mapping;
    std::uint32_t noise = 0;
};

// Rotate the rounding thresholds each step, then mix the step and index
// together. Each half supplies a separate fraction on the code grid.
constexpr std::uint32_t index_stride = 0x9e3779b9u;
constexpr std::uint32_t step_stride = 0x9e379e37u;
constexpr std::uint32_t multiplier = 0xa4abaed5u;
constexpr std::uint32_t nearest = 0x80008000u;

inline std::uint32_t thresholds(std::uint32_t base, std::size_t i) noexcept {
    const auto x = base + std::uint32_t(i) * index_stride;
    return (x ^ (x >> 15)) * multiplier;
}

inline float read_tagged_scale(const Byte* data) noexcept {
    float scale;
    std::memcpy(&scale, data, sizeof scale);
    return scale;
}

inline void write_tagged_scale(Byte* data, float scale) noexcept {
    std::memcpy(data, &scale, sizeof scale);
}

// A maximum is non-negative. Its spare sign bit records whether the
// corresponding group of codes uses a power curve instead of a line.
struct Grid {
    Scales scales;
    bool power_m, power_v;
};

inline Grid read_grid(const Byte* m, const Byte* v) noexcept {
    const float sm = read_tagged_scale(m), sv = read_tagged_scale(v);
    return {{std::abs(sm), std::abs(sv)}, std::signbit(sm), std::signbit(sv)};
}

inline bool needs_power(const float* values, std::size_t n, float cutoff) noexcept {
    for (std::size_t i = 0; i < n; ++i) {
        const float x = std::abs(values[i]);
        if (x > 0 && x < cutoff) return true;
    }
    return false;
}

inline Grid write_grid(Block block, Scales peaks, const float* m, const float* v) noexcept {
    bool pm = block.mapping == Mapping::power, pv = pm;
    if (block.mapping == Mapping::dynamic) {
        // Switch near the normalized magnitude where the power curve's
        // local spacing becomes finer than uniform spacing.
        pm = needs_power(m, block.layout.count, peaks.m * 0.25f);
        pv = needs_power(v, block.layout.count, peaks.v * 0.15749f);
    }
    write_tagged_scale(block.m, pm ? -peaks.m : peaks.m);
    write_tagged_scale(block.v, pv ? -peaks.v : peaks.v);
    return {peaks, pm, pv};
}

void pack64(Byte* dst, const Byte* codes) noexcept;
void unpack64(Byte* codes, const Byte* src) noexcept;

struct Levels {
    int m, v;
};
constexpr Levels header{90, 180}, body{127, 255};

inline float decode(Byte code, int levels, int center, float scale, int exponent) noexcept {
    const float u = static_cast<float>(int(code) - center) / static_cast<float>(levels);
    float magnitude = std::abs(u);
    if (exponent >= 2) magnitude *= magnitude;
    if (exponent == 4) magnitude *= magnitude;
    return std::copysign(magnitude * scale, u);
}

inline Byte encode(float x, float scale, int levels, int center, int exponent, float offset) noexcept {
    if (scale == 0.0f) return static_cast<Byte>(center);
    float u = std::abs(x) / scale;
    if (exponent >= 2) u = std::sqrt(u);
    if (exponent == 4) u = std::sqrt(u);
    // Guard conversion to int even for non-finite intermediates.
    if (!(u >= 0 && u <= 1)) return static_cast<Byte>(center);
    const int code = static_cast<int>(u * static_cast<float>(levels) + offset);
    return static_cast<Byte>(center + (x < 0.0f ? -code : code));
}

inline void decode_pair(float& m, float& v, Byte cm, Byte cv, Grid grid,
                        Levels levels) noexcept {
    m = decode(cm, levels.m, levels.m, grid.scales.m, grid.power_m ? 2 : 1);
    v = decode(cv, levels.v, 0, grid.scales.v, grid.power_v ? 4 : 1);
}

inline void encode_pair(Byte& cm, Byte& cv, float m, float v, Grid grid,
                        Levels levels, std::uint32_t noise, bool stepping) noexcept {
    const auto rm = float(noise & 65535u) * 0x1p-16f;
    const auto rv = float(noise >> 16) * 0x1p-16f;
    cm = encode(m, grid.scales.m, levels.m, levels.m, grid.power_m ? 2 : 1, rm);
    cv = encode(v, grid.scales.v, levels.v, 0, grid.power_v ? 4 : 1, rv);
    // Avoid flushing a positive variance to zero while momentum survives.
    if (stepping && v > 0 && cv == 0) cv = 1;
}

// Process each packed group through a fixed stack buffer. Remaining codes
// are consumed in place, with no padding at the end of the tensor.
template<bool Writing, class M, class F>
inline void visit_codes(const Layout& layout, M* m, M* v, F visit) noexcept {
    m += sizeof(float);
    v += sizeof(float);
    std::size_t i = 0;
    for (std::size_t k = 0; k < layout.groups; ++k) {
        Byte a[group], b[group];
        if constexpr (!Writing) {
            unpack64(a, m);
            unpack64(b, v);
        }
        visit(i, i + group, a, b, header);
        if constexpr (Writing) {
            pack64(m, a);
            pack64(v, b);
        }
        i += group;
        m += packed;
        v += packed;
    }
    if (i < layout.count) visit(i, layout.count, m, v, body);
}

struct Parameters {
    float b1, b2, one_minus_b1, one_minus_b2, inv_bias1, inv_bias2;
    float lr, decay_delta, eps, clip;
};

inline void update(float& w, float& m, float& v, float gradient, const Parameters& p) noexcept {
    const float g = gradient * p.clip;
    m = std::fma(p.one_minus_b1, g, p.b1 * m);
    v = std::fma(p.one_minus_b2 * g, g, p.b2 * v);
    const float direction = (m * p.inv_bias1) / (std::sqrt(v * p.inv_bias2) + p.eps);
    w = std::fma(-p.lr, direction, std::fma(p.decay_delta, w, w));
}

using Kernel = void (*)(Block, float*, const float*, const Parameters&) noexcept;
void scalar_block(Block, float*, const float*, const Parameters&) noexcept;
void avx2_block(Block, float*, const float*, const Parameters&) noexcept;

} // namespace adamw8::detail
