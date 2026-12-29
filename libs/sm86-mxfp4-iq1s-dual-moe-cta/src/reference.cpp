#include <dual_moe/gemv.hpp>

#include "grid.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace dual_moe {
namespace {

float binary16(unsigned bits) noexcept {
    const int exp = (bits >> 10) & 31;
    const int frac = bits & 1023;
    float magnitude;
    if (exp == 31) {
        magnitude = frac ? std::numeric_limits<float>::quiet_NaN()
                         : std::numeric_limits<float>::infinity();
    } else if (exp == 0) {
        magnitude = std::ldexp(static_cast<float>(frac), -24);
    } else {
        magnitude = std::ldexp(static_cast<float>(1024 + frac), exp - 25);
    }
    return (bits & 0x8000) ? -magnitude : magnitude;
}

} // namespace

std::array<float, mx_width> decode_mxfp4(const std::uint8_t* block, Packing packing) noexcept {
    constexpr float magnitude[] = {0, 0.5f, 1, 1.5f, 2, 3, 4, 6};
    const float scale = block[0] == 255 ? std::numeric_limits<float>::quiet_NaN()
                                       : std::ldexp(1.0f, int(block[0]) - 127);
    std::array<float, mx_width> result;
    for (int i = 0; i < mx_width; ++i) {
        const bool adjacent = packing == Packing::adjacent;
        const int byte = adjacent ? i / 2 : i % 16;
        const int nibble = adjacent ? i % 2 : i / 16;
        const int code = block[1 + byte] >> (4 * nibble);
        const float value = magnitude[code & 7] * scale;
        result[i] = (code & 8) ? -value : value;
    }
    return result;
}

std::array<float, iq_width> decode_iq1_s(const std::uint8_t* block) noexcept {
    const float d = binary16(block[0] + 256u * block[1]);
    std::array<float, iq_width> result;
    for (int group = 0; group < 8; ++group) {
        const int h = block[34 + 2 * group] + 256 * block[35 + 2 * group];
        const float scale = d * static_cast<float>(1 + 2 * ((h >> 12) & 7));
        const float delta = (h & 0x8000) ? -0.125f : 0.125f;
        for (int sub = 0; sub < 4; ++sub) {
            const int low = block[2 + 4 * group + sub];
            const int index = low + 256 * ((h >> (3 * sub)) & 7);
            int word = detail::grid[index];
            for (int j = 0; j < 8; ++j) {
                const int trit = (word % 4) - 1;
                result[32 * group + 8 * sub + j] = scale * (static_cast<float>(trit) + delta);
                word /= 4;
            }
        }
    }
    return result;
}

bool valid(const Batch& batch) noexcept {
    const Shape& s = batch.shape;
    return s.m >= 1 && s.m <= max_m && s.routes >= 1 && s.routes <= 65535 &&
           s.experts >= 1 && s.n_core >= 0 && s.n_core <= s.experts &&
           (s.projection == Projection::up || s.projection == Projection::down) &&
           (s.packing == Packing::adjacent || s.packing == Packing::split_halves) &&
           (batch.slots || s.routes <= s.experts) && batch.input && batch.output &&
           (s.n_core == 0 || batch.mx) && (s.n_core == s.experts || batch.iq);
}

bool reference(const Batch& batch) noexcept {
    if (!valid(batch)) {
        return false;
    }
    const Shape& s = batch.shape;
    const int k = s.columns();
    const int n = s.rows();
    for (int r = 0; r < s.routes; ++r) {
        const int slot = batch.slots ? batch.slots[r] : r;
        float* out = batch.output + std::size_t(r) * s.m * n;
        if (slot < 0 || slot >= s.experts) {
            std::fill_n(out, s.m * n, 0.0f);
            continue;
        }
        const bool core = slot < s.n_core;
        const auto* weights = core ? batch.mx + slot * mx_matrix_bytes
                                   : batch.iq + (slot - s.n_core) * iq_matrix_bytes;
        const float* in = batch.input + (s.broadcast ? 0 : std::size_t(r) * s.m * k);
        for (int row = 0; row < n; ++row) {
            // Expand each block once even for M > 1. Accumulate independently
            // in column order without sharing any lane arithmetic with CUDA.
            std::array<double, max_m> sums{};
            auto accumulate = [&](int col, const auto& values) {
                for (int m = 0; m < s.m; ++m) {
                    const float* x = in + m * k + col;
                    for (std::size_t i = 0; i < values.size(); ++i) {
                        sums[m] += double(x[i]) * values[i];
                    }
                }
            };
            if (core) {
                for (int col = 0; col < k; col += mx_width, weights += mx_bytes) {
                    accumulate(col, decode_mxfp4(weights, s.packing));
                }
            } else {
                for (int col = 0; col < k; col += iq_width, weights += iq_bytes) {
                    accumulate(col, decode_iq1_s(weights));
                }
            }
            for (int m = 0; m < s.m; ++m) {
                out[m * n + row] = static_cast<float>(sums[m]);
            }
        }
    }
    return true;
}

} // namespace dual_moe
