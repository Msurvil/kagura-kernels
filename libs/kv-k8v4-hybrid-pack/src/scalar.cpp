// SPDX-License-Identifier: MIT
#include "decode.hpp"
#include "half.hpp"
#include "kernels.hpp"

namespace k8v4::detail {
namespace {

int quantize(float x, float lo, float hi) noexcept {
    return static_cast<int>(std::nearbyint(std::max(lo, std::min(hi, x))));
}

void pack_k(const float* src, BlockK8* dst, std::size_t n) noexcept {
    for (std::size_t b = 0; b < n; ++b, src += block_size) {
        float peak = 0.0f;
        for (std::size_t j = 0; j < block_size; ++j)
            peak = std::max(peak, std::abs(src[j]));
        dst[b].scale = encode_scale(peak / 127.0f);
        const float inv = inverse_scale(dst[b].scale);
        for (std::size_t j = 0; j < block_size; ++j)
            dst[b].qs[j] = static_cast<std::int8_t>(quantize(src[j] * inv, -127, 127));
    }
}

void unpack_k(const BlockK8* src, float* dst, std::size_t n) noexcept {
    for (std::size_t b = 0; b < n; ++b, dst += block_size) {
        const float scale = from_half(src[b].scale);
        for (std::size_t j = 0; j < block_size; ++j)
            dst[j] = scale * src[b].qs[j];
    }
}

void pack_v(const float* src, BlockV4* dst, std::size_t n) noexcept {
    for (std::size_t b = 0; b < n; ++b, src += block_size) {
        const auto [lo, hi] = std::minmax_element(src, src + block_size);
        dst[b].min_val = to_half(*lo == 0.0f ? 0.0f : *lo);
        dst[b].scale = value_scale(*lo, *hi);
        const float base = from_half(dst[b].min_val);
        const float inv = inverse_scale(dst[b].scale);
        for (std::size_t j = 0; j < block_size; j += 2) {
            const int even = quantize((src[j] - base) * inv, 0, 15);
            const int odd = quantize((src[j + 1] - base) * inv, 0, 15);
            dst[b].qs[j / 2] = static_cast<std::uint8_t>(even | (odd << 4));
        }
    }
}

template<bool Add>
void apply_v(const BlockV4* src, float weight, float* dst, std::size_t n) noexcept {
    for (std::size_t b = 0; b < n; ++b, dst += block_size) {
        const float scale = from_half(src[b].scale);
        const float base = from_half(src[b].min_val);
        for (std::size_t j = 0; j < block_size; ++j) {
            const auto code = (src[b].qs[j / 2] >> (4 * (j % 2))) & 15;
            const float value = base + scale * static_cast<float>(code);
            if constexpr (Add) dst[j] += weight * value;
            else dst[j] = value;
        }
    }
}

void unpack_v(const BlockV4* src, float* dst, std::size_t n) noexcept {
    apply_v<false>(src, 1.0f, dst, n);
}

float dot(const float* q, const BlockK8* key, std::size_t n) noexcept {
    float sum = 0.0f;
    for (std::size_t b = 0; b < n; ++b, q += block_size) {
        const float scale = from_half(key[b].scale);
        for (std::size_t j = 0; j < block_size; ++j)
            sum += q[j] * (scale * key[b].qs[j]);
    }
    return sum;
}

}  // namespace

constinit const Kernels scalar{
    pack_k, unpack_k, pack_v, unpack_v, dot, apply_v<true>, decode<dot, apply_v<true>>
};

}  // namespace k8v4::detail
