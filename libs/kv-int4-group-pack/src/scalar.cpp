// SPDX-License-Identifier: MIT
#include "detail.hpp"

#include <cmath>

namespace kv_int4::detail {
namespace {

float sanitize(float x) noexcept {
    return std::isnan(x) ? 0.0f : std::clamp(x, -half_max, half_max);
}

template<class Block>
void pack(const float* src, Block* dst, std::size_t count) noexcept {
    for (std::size_t b = 0; b < count; ++b, src += group_size) {
        float lo = half_max, hi = -half_max;
        for (std::size_t i = 0; i < group_size; ++i) {
            const float x = sanitize(src[i]);
            lo = std::min(lo, x);
            hi = std::max(hi, x);
        }
        const auto q = init_block(dst[b], lo, hi);
        const auto code = [q](float x) {
            constexpr int bias = asymmetric<Block> ? 0 : 8;
            const float scaled = (sanitize(x) - q.offset) * q.inverse;
            const int rounded = static_cast<int>(std::nearbyint(scaled));
            return std::clamp(rounded + bias, 0, 15);
        };
        for (std::size_t i = 0; i < group_size / 2; ++i) {
            dst[b].qs[i] = static_cast<std::uint8_t>(code(src[2*i]) | (code(src[2*i+1]) << 4));
        }
    }
}

// The consumer sees one scalar at a time, including in the two fused operations.
template<class Block, class Consumer>
inline void decode(const Block* src, std::size_t count, Consumer consume) noexcept {
    for (std::size_t b = 0; b < count; ++b) {
        const float scale = decode_half(src[b].scale);
        float offset = 0.0f;
        if constexpr (asymmetric<Block>) offset = decode_half(src[b].zero_min);
        constexpr int bias = asymmetric<Block> ? 0 : 8;
        for (std::size_t i = 0; i < group_size / 2; ++i) {
            const int byte = src[b].qs[i];
            const auto pos = group_size * b + 2 * i;
            consume(pos, static_cast<float>((byte & 15) - bias) * scale + offset);
            consume(pos + 1, static_cast<float>((byte >> 4) - bias) * scale + offset);
        }
    }
}

template<class Block>
void unpack(const Block* src, float* dst, std::size_t count) noexcept {
    decode(src, count, [dst](std::size_t i, float x) { dst[i] = x; });
}

template<class Block>
float dot(const float* query, const Block* keys, std::size_t count) noexcept {
    float sum = 0;
    decode(keys, count, [&](std::size_t i, float x) { sum += query[i] * x; });
    return sum;
}

template<class Block>
void accum(float* out, float weight, const Block* values, std::size_t count) noexcept {
    decode(values, count, [=](std::size_t i, float x) { out[i] += weight * x; });
}

}  // namespace

const BackendKernels scalar{{pack, unpack, dot, accum}, {pack, unpack, dot, accum}};

}  // namespace kv_int4::detail
