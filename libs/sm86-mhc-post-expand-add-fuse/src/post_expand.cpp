#include <mhc/post_expand.hpp>

#include "validate.hpp"

#include <cmath>

namespace mhc {

bool split(const Operation& op, Scratch scratch) noexcept {
    if (!detail::valid(op, &scratch)) {
        return false;
    }

    for (int i = 0; i < op.m * hidden; ++i) {
        scratch.sum[i] = bf16::from_float(op.routed[i].to_float() + op.shared[i].to_float());
    }
    for (int row = 0; row < op.m * streams; ++row) {
        for (int h = 0; h < hidden; ++h) {
            const float expert = scratch.sum[(row / streams) * hidden + h].to_float();
            scratch.expanded[row * hidden + h] = bf16::from_float(op.post[row] * expert);
        }
    }
    for (int t = 0; t < op.m; ++t) {
        for (int h = 0; h < hidden; ++h) {
            const int base = t * streams * hidden + h;
            bf16 result[streams];
            for (int s = 0; s < streams; ++s) {
                float residual = 0.0f;
                if (op.mix.empty()) {
                    residual = op.residual[base + s * hidden].to_float();
                } else {
                    const auto row = (t * streams + s) * streams;
                    for (int i = 0; i < streams; ++i) {
                        const float x = op.residual[base + i * hidden].to_float();
                        residual = std::fma(op.mix[row + i], x, residual);
                    }
                }
                result[s] = bf16::from_float(residual + scratch.expanded[base + s * hidden].to_float());
            }
            for (int s = 0; s < streams; ++s) {
                op.output[base + s * hidden] = result[s];
            }
        }
    }
    return true;
}

bool fused(const Operation& op) noexcept {
    if (!detail::valid(op)) {
        return false;
    }

    for (int t = 0; t < op.m; ++t) {
        for (int h = 0; h < hidden; ++h) {
            const int expert = t * hidden + h;
            const float sum = bf16::from_float(op.routed[expert].to_float() +
                                               op.shared[expert].to_float()).to_float();
            const int base = t * streams * hidden + h;
            float x[streams];
            for (int i = 0; i < streams; ++i) {
                x[i] = op.residual[base + i * hidden].to_float();
            }
            for (int s = 0; s < streams; ++s) {
                const int row = t * streams + s;
                const float delta = bf16::from_float(sum * op.post[row]).to_float();
                float value = x[s];
                if (!op.mix.empty()) {
                    value = 0.0f;
                    for (int i = 0; i < streams; ++i) {
                        value = std::fma(op.mix[row * streams + i], x[i], value);
                    }
                }
                op.output[base + s * hidden] = bf16::from_float(value + delta);
            }
        }
    }
    return true;
}

} // namespace mhc
