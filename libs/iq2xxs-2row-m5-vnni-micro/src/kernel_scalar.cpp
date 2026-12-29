#include "internal.hpp"
#include <iq2xxs/tables.hpp>

namespace iq2xxs::detail {
namespace {
void quantize_scalar(const float* x, BlockQ8K* out, size_t count) noexcept {
    for (size_t b = 0; b < count; ++b, x += block_size) {
        float peak = 0;
        for (size_t i = 0; i < block_size; ++i) peak = std::max(peak, std::abs(x[i]));
        const float d = out[b].d = q8_scale(peak);
        const float inv = d ? 1.0f / d : 0.0f;
        for (size_t i = 0; i < block_size; ++i) {
            out[b].qs[i] = static_cast<std::int8_t>(std::nearbyint(x[i] * inv));
        }
    }
}

// Portable reference. Reuse each decoded coefficient across all tokens.
void row(const BlockIQ2XXS* w, const BlockQ8K* x, size_t m, size_t blocks,
         float* result) noexcept {
    for (size_t b = 0; b < blocks; ++b) {
        const float d = fp16(w[b].d) * 0.25f;
        for (size_t s = 0; s < 8; ++s) {
            const auto* p = w[b].qs + 4 * s;
            const auto ids = word(p), meta = word(p + 2);
            int dots[max_tokens]{};
            for (unsigned lane = 0; lane < 32; ++lane) {
                const unsigned group = lane / 8, bit = lane % 8;
                const auto pattern = grid[(ids >> (group * 8)) & 255];
                const auto mask = signs[(meta >> (group * 7)) & 127];
                const int mag = static_cast<int>((pattern >> (bit * 8)) & 255);
                const int weight = mask & (1u << bit) ? -mag : mag;
                for (size_t t = 0; t < m; ++t) {
                    dots[t] += weight * x[t * blocks + b].qs[s * 32 + lane];
                }
            }
            const float scale = d * (0.5f + static_cast<float>(meta >> 28));
            for (size_t t = 0; t < m; ++t) {
                result[t] += static_cast<float>(dots[t]) * (scale * x[t * blocks + b].d);
            }
        }
    }
}

void multiply_scalar(const Matrix& a) noexcept {
    for (size_t n = 0; n < a.rows; ++n) {
        float gate[max_tokens]{}, up[max_tokens]{};
        row(a.w + n * a.blocks, a.qx, a.tokens, a.blocks, gate);
        if (a.up) row(a.up + n * a.blocks, a.qx, a.tokens, a.blocks, up);
        for (size_t t = 0; t < a.tokens; ++t) {
            a.out[t * a.stride + n] = a.up ? swiglu(gate[t], up[t]) : gate[t];
        }
    }
}
} // namespace
const Kernels scalar{quantize_scalar, multiply_scalar};
} // namespace iq2xxs::detail
