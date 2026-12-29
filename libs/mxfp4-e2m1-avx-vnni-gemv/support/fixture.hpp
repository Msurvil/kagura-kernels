// SPDX-License-Identifier: MIT
#pragma once

#include <mxfp4/mxfp4.hpp>

#include <cmath>
#include <vector>

namespace fixture {
using namespace mxfp4;

inline constexpr Backend backends[] = {Backend::Scalar, Backend::AVX2, Backend::AVX_VNNI};

inline const char* name(Backend b) {
    switch (b) {
    case Backend::Scalar: return "Scalar";
    case Backend::AVX2: return "AVX2";
    case Backend::AVX_VNNI: return "AVX-VNNI";
    default: return "Auto";
    }
}

struct Random {
    std::uint32_t state;
    std::uint32_t next() {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        return state;
    }

    std::vector<float> inputs(std::size_t size) {
        std::vector<float> v(size);
        for (auto& x : v) x = static_cast<float>(next() >> 8) * 0x1p-23f - 1.0f;
        return v;
    }

    void fill(std::span<BlockMXFP4> weights, std::size_t K) {
        const int exponent = 126 - static_cast<int>(std::log2(K) * 0.5);
        for (auto& b : weights) {
            b.e8m0 = static_cast<std::uint8_t>(exponent + static_cast<int>(next() % 3) - 1);
            for (auto& q : b.qs) q = static_cast<std::uint8_t>(next() >> 24);
        }
    }
};

struct Expert {
    std::size_t H, I, sg, su, sd;
    std::vector<BlockMXFP4> gate, up, down;

    Expert(std::size_t h, std::size_t i, Random& rng, std::size_t pad = 0)
        : H(h), I(i), sg(h / 32 + pad), su(h / 32 + 2 * pad), sd(i / 32 + 3 * pad),
          gate(i * sg), up(i * su), down(h * sd) {
        rng.fill(gate, H);
        rng.fill(up, H);
        rng.fill(down, I);
    }

    Mxfp4ExpertView view() const {
        return {H, I, {gate, I, H, sg}, {up, I, H, su}, {down, H, I, sd}};
    }
};

inline double cosine(std::span<const float> a, std::span<const float> b) {
    double xy = 0, xx = 0, yy = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double x = a[i], y = b[i];
        xy += x * y;
        xx += x * x;
        yy += y * y;
    }
    return xy / std::sqrt(xx * yy);
}

inline double threshold(Backend b) {
    return b == Backend::AVX_VNNI ? 0.9995 : 0.9998;
}
} // namespace fixture
