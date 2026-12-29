// SPDX-License-Identifier: MIT
#pragma once

#include <mla/float16.hpp>
#include <mla/mla.hpp>

#include <algorithm>
#include <cmath>
#include <random>
#include <vector>

namespace samples {

using std::size_t;

// Reproducible, approximately unit-variance queries, latent states and
// projected keys/values. Generation and packing are outside decode.
struct Data {
    std::vector<float> q, pe, uk, uv, latent, rope;
    std::vector<std::uint16_t> latent16, rope16;

    explicit Data(const mla::Shape& s, unsigned seed = 42)
        : q(s.n_heads * s.d_nope), pe(s.n_heads * s.d_rope),
          uk(q.size() * s.d_c), uv(s.n_heads * s.d_v * s.d_c),
          latent(s.seq_len * s.d_c), rope(s.seq_len * s.d_rope) {
        std::mt19937 rng(seed);
        auto fill = [&](std::vector<float>& x, float amplitude) {
            for (float& value : x) {
                value = (static_cast<float>(rng() >> 8) * 0x1p-23f - 1.0f) * amplitude;
            }
        };
        const float unit = std::sqrt(3.0f);
        const float weight = unit / std::sqrt(static_cast<float>(s.d_c));
        fill(q, unit);
        fill(pe, unit);
        fill(uk, weight);
        fill(uv, weight);
        fill(latent, unit);
        fill(rope, unit);
    }

    mla::Inputs inputs(mla::CacheType type = mla::CacheType::FP32) {
        if (type == mla::CacheType::FP32) {
            return {q, pe, uk, uv, std::as_bytes(std::span(latent)), std::as_bytes(std::span(rope))};
        }
        auto pack = type == mla::CacheType::FP16 ? mla::float_to_fp16 : mla::float_to_bf16;
        latent16.resize(latent.size());
        rope16.resize(rope.size());
        std::transform(latent.begin(), latent.end(), latent16.begin(), pack);
        std::transform(rope.begin(), rope.end(), rope16.begin(), pack);
        return {q, pe, uk, uv, std::as_bytes(std::span(latent16)),
                std::as_bytes(std::span(rope16)), type};
    }
};

inline float max_error(std::span<const float> x, std::span<const float> y) {
    float worst = 0.0f;
    for (size_t i = 0; i < x.size(); ++i) {
        const float diff = std::abs(x[i] - y[i]);
        if (!std::isfinite(diff)) return diff;
        worst = std::max(worst, diff);
    }
    return worst;
}

} // namespace samples
