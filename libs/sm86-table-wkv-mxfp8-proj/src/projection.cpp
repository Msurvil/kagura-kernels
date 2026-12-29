// SPDX-License-Identifier: MIT
#include <wkv/projection.hpp>

#include "math.hpp"
#include "validation.hpp"

#include <cmath>

namespace wkv {

Status validate(const Request& r) noexcept {
    if (r.tokens < 1 || r.tokens > max_tokens) return Status::invalid_tokens;
    if (!(r.epsilon > 0.0f && std::isfinite(r.epsilon))) return Status::invalid_epsilon;
    const auto rows = static_cast<std::size_t>(r.tokens);
    if (!detail::valid_buffer(r.weights.codes, weight_count) ||
        !detail::valid_buffer(r.weights.scales, scale_count) ||
        !detail::valid_buffer(r.input, rows * input_size) ||
        !detail::valid_buffer(r.gate, rows * hidden_size) ||
        !detail::valid_buffer(r.residual, rows * hidden_size) ||
        !detail::valid_buffer(r.output, rows * hidden_size)) return Status::invalid_buffer;
    if (detail::overlaps_inputs(r, r.output)) return Status::overlap;
    return Status::success;
}

namespace {

// Mirror a warp shuffle-down tree, including its rounding points.
template<int Width>
float reduce(float (&values)[Width]) noexcept {
    for (int stride = Width / 2; stride; stride /= 2) {
        for (int i = 0; i < stride; ++i) values[i] += values[i + stride];
    }
    return values[0];
}

void finish(const Request& r, int token) noexcept {
    const int offset = token * hidden_size;
    float* row = r.output.data() + offset;
    float groups[8]{};
    for (int group = 0; group < 8; ++group) {
        float lanes[32]{};
        for (int base = group * 32; base < hidden_size; base += 256) {
            for (int j = 0; j < 32; ++j) {
                const float x = row[base + j];
                lanes[j] = detail::madd(x, x, lanes[j]);
            }
        }
        groups[group] = reduce(lanes);
    }
    const float inv = detail::inverse_rms(reduce(groups), r.epsilon);
    for (int h = 0; h < hidden_size; ++h) {
        row[h] = detail::blend(row[h], inv, r.gate[offset + h], r.residual[offset + h]);
    }
}

// Scalar oracle uses the format equations directly, independently of both LUTs.
float decode(std::uint8_t code, std::uint8_t scale) noexcept {
    if ((code & 127) == 127 || scale == 255) return std::numeric_limits<float>::quiet_NaN();
    const int exponent = (code >> 3) & 15;
    const int significand = (code & 7) + (exponent ? 8 : 0);
    const float magnitude = std::ldexp(static_cast<float>(significand),
                                       (exponent ? exponent : 1) - 10 + scale - 127);
    return (code & 128) ? -magnitude : magnitude;
}

template<bool Expanded>
void project(const Request& r, const float* expanded) noexcept {
    for (int m = 0; m < r.tokens; ++m) {
        const float* x = r.input.data() + m * input_size;
        for (int h = 0; h < hidden_size; ++h) {
            float sums[32]{};
            for (int pack = 0; pack < input_size / 16; ++pack) {
                const int base = h * input_size + pack * 16;
                float scale = 1.0f;
                if constexpr (!Expanded) scale = tables.scales[r.weights.scales[base / block_size]];
                float v = sums[pack % 32];
                for (int j = 0; j < 16; ++j) {
                    float w;
                    if constexpr (Expanded) w = expanded[base + j];
                    else w = tables.values[r.weights.codes[base + j]] * scale;
                    v = detail::madd(w, x[pack * 16 + j], v);
                }
                sums[pack % 32] = v;
            }
            r.output[m * hidden_size + h] = reduce(sums);
        }
        finish(r, m);
    }
}

}  // namespace

Status reference(const Request& r) noexcept {
    if (const auto status = validate(r); status != Status::success) return status;
    for (int m = 0; m < r.tokens; ++m) {
        for (int h = 0; h < hidden_size; ++h) {
            float sums[32]{};
            for (int i = 0; i < input_size; ++i) {
                const int k = h * input_size + i;
                const float w = decode(r.weights.codes[k], r.weights.scales[k / block_size]);
                float& sum = sums[(i / 16) % 32];
                sum = detail::madd(w, r.input[m * input_size + i], sum);
            }
            r.output[m * hidden_size + h] = reduce(sums);
        }
        finish(r, m);
    }
    return Status::success;
}

Status fused(const Request& r) noexcept {
    if (const auto status = validate(r); status != Status::success) return status;
    project<false>(r, nullptr);
    return Status::success;
}

Status separate(const Request& r, std::span<float> expanded) noexcept {
    const auto status = detail::validate_workspace(r, expanded, weight_count);
    if (status != Status::success) return status;
    for (int i = 0; i < weight_count; i += block_size) {
        const float scale = tables.scales[r.weights.scales[i / block_size]];
        for (int j = 0; j < block_size; ++j) {
            expanded[i + j] = tables.values[r.weights.codes[i + j]] * scale;
        }
    }
    project<true>(r, expanded.data());
    return Status::success;
}

}  // namespace wkv
