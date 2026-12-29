// SPDX-License-Identifier: MIT
#include "kernels.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace dspark::detail {

// Clean-room ternary grid. The permutation samples 2048 distinct base-3 vectors.
const Grid grid = [] {
    Grid table{};
    for (unsigned i = 0; i < table.size(); ++i) {
        unsigned code = (i * 4051 + 107) % 6561;
        for (auto& v : table[i]) {
            v = std::int8_t((int(code % 3) - 1) * 8);
            code /= 3;
        }
    }
    return table;
}();

namespace {
std::uint32_t random_word(std::uint32_t& seed) noexcept {
    seed = seed * 747796405u + 2891336453u;
    std::uint32_t x = ((seed >> ((seed >> 28) + 4)) ^ seed) * 277803737u;
    return (x >> 22) ^ x;
}

std::uint16_t pack_scale(float normal) noexcept {
    return std::uint16_t((std::bit_cast<std::uint32_t>(normal) + 4096u - 0x38000000u) >> 13);
}

float reduce(const float* s) noexcept {
    const float a = s[0] + s[4], b = s[1] + s[5], c = s[2] + s[6], d = s[3] + s[7];
    return (a + c) + (b + d);
}
} // namespace

Matrix::Matrix(Format fmt, std::size_t r, std::size_t c, std::uint32_t& seed)
    : format(fmt), rows(r), cols(c) {
    const float limit = std::sqrt(3.0f / float(cols));
    const auto n = rows * cols;
    switch (format) {
    case Format::q8_0:
        q8.resize(n);
        scales.reserve(n / block);
        for (std::size_t base = 0; base < n; base += block) {
            int peak = 0;
            for (std::size_t i = 0; i < block; ++i) {
                const int v = int(random_word(seed) % 255) - 127;
                peak = std::max(peak, std::abs(v));
                q8[base + i] = std::int8_t(v);
            }
            const float gain = 0.75f + float(random_word(seed) >> 24) / 512.0f;
            const float step = expand_scale(pack_scale(limit * gain / 127));
            scales.push_back(step);
            // Each block has a representative at full scale.
            if (peak < 127) q8[base + random_word(seed) % block] = (peak & 1) ? 127 : -127;
        }
        break;
    case Format::iq1_s:
        iq.resize(n / superblock);
        for (auto& b : iq) {
            b.scale = pack_scale(limit / 12.0f);
            for (auto& g : b.group) {
                for (auto& v : g.low) v = std::uint8_t(random_word(seed));
                g.metadata = std::uint16_t(random_word(seed));
            }
        }
        break;
    case Format::bf16:
        bf.resize(n);
        for (auto& b : bf) {
            const float v = (float(random_word(seed) >> 8) / 8388608.0f - 1.0f) * limit;
            const auto bits = std::bit_cast<std::uint32_t>(v);
            b = std::uint16_t((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
        }
        break;
    default: throw std::invalid_argument("Invalid projection format");
    }
}

void Activations::prepare(const float* values, std::size_t n, bool quantize) {
    fp = values;
    if (!quantize) return;
    for (std::size_t base = 0; base < n; base += block) {
        float peak = 0;
        for (std::size_t i = 0; i < block; ++i)
            peak = std::max(peak, std::abs(values[base + i]));
        scales[base / block] = peak / 127;
        const float inv = peak > 1e-30f ? 127 / peak : 0;
        for (std::size_t i = 0; i < block; ++i) {
            const float v = values[base + i] * inv;
            q8[base + i] = std::int8_t(v + std::copysign(0.5f, v));
        }
    }
}

void scalar(const Matrix& w, const Activations& x, float* out, std::size_t start, std::size_t end) {
    for (auto r = start; r < end; ++r) {
        float sums[8]{};
        const auto offset = r * w.cols;
        if (w.format == Format::bf16) {
            for (std::size_t i = 0; i < w.cols; ++i) {
                const auto bits = std::uint32_t(w.bf[offset + i]) << 16;
                sums[i % 8] += x.fp[i] * std::bit_cast<float>(bits);
            }
        } else {
            for (std::size_t i = 0; i < w.cols; i += block) {
                const std::int8_t* weights;
                std::int8_t decoded[block];
                float scale;
                if (w.format == Format::q8_0) {
                    weights = w.q8.data() + offset + i;
                    scale = w.scales[(offset + i) / block];
                } else {
                    const auto& b = w.iq[(offset + i) / superblock];
                    const auto& g = b.group[(i / block) % 8];
                    scale = expand_scale(b.scale) * factor(g);
                    for (unsigned a = 0; a < 4; ++a) {
                        const auto& values = grid[index(g, a)];
                        for (unsigned j = 0; j < 8; ++j)
                            decoded[8 * a + j] = std::int8_t(values[j] + shift(g));
                    }
                    weights = decoded;
                }
                const float combined = scale * x.scales[i / block];
                for (unsigned j = 0; j < 8; ++j) {
                    int dot = 0;
                    for (unsigned k = 0; k < 4; ++k)
                        dot += int(weights[4 * j + k]) * x.q8[i + 4 * j + k];
                    sums[j] += float(dot) * combined;
                }
            }
        }
        out[r] = reduce(sums);
    }
}
} // namespace dspark::detail
