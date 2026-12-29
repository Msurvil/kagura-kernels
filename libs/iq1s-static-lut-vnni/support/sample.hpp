// SPDX-License-Identifier: MIT
#pragma once

#include <iq1s/iq1s.hpp>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <vector>

namespace sample {

using namespace iq1s;

inline constexpr Kernel kernels[] = {
    Kernel::AVX2_Baseline, Kernel::AVX2_StaticLutDeferred,
    Kernel::AVX_VNNI_Baseline, Kernel::AVX_VNNI_StaticLutDeferred
};

struct Random {
    std::uint32_t state;
    std::uint32_t next() {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        return state;
    }
    float unit() { return float(next() >> 8) * 0x1p-24f; }
};

inline std::vector<float> inputs(std::size_t n, unsigned seed) {
    Random rng{seed};
    std::vector<float> x(n);
    for (float& v : x) v = 2.0f * (rng.unit() + rng.unit() + rng.unit() - 1.5f);
    return x;
}

inline void fill(std::span<BlockIQ1S> blocks, std::size_t cols, Random& rng) {
    // All 256-bit index payloads and all 16-bit tags encode legal choices.
    // Vary binary16 scales around a fan-in normalized amplitude.
    BlockIQ1S base{};
    if (!pack_iq1s(1.0f / (7.0f * std::sqrt(float(cols))), {}, base)) std::abort();
    for (auto& block : blocks) {
        block.d = static_cast<std::uint16_t>(base.d + (rng.next() & 511) - 256);
        for (unsigned j = 0; j < 32; j += 4) {
            const auto bytes = std::bit_cast<std::array<std::uint8_t, 4>>(rng.next());
            std::copy(bytes.begin(), bytes.end(), block.qs + j);
        }
        for (auto& h : block.qh) h = static_cast<std::uint16_t>(rng.next());
    }
}

struct Expert {
    std::size_t h, i;
    std::vector<BlockIQ1S> weights;

    Expert(std::size_t hidden, std::size_t intermediate, unsigned seed)
        : h(hidden), i(intermediate), weights(3 * (h * i / QK_K)) {
        Random rng{seed};
        const auto n = weights.size() / 3;
        std::span<BlockIQ1S> all = weights;
        fill(all.first(2 * n), h, rng);
        fill(all.last(n), i, rng);
    }

    ExpertView view() const {
        const auto n = weights.size() / 3;
        std::span<const BlockIQ1S> all = weights;
        return {{all.first(n), i, h}, {all.subspan(n, n), i, h}, {all.last(n), h, i}};
    }
};

inline double min_cosine(std::span<const float> a, std::span<const float> b, std::size_t h) {
    double result = 1;
    for (std::size_t offset = 0; offset < a.size(); offset += h) {
        double aa = 0, ab = 0, bb = 0;
        for (std::size_t j = offset; j < offset + h; ++j) {
            aa += double(a[j]) * a[j];
            ab += double(a[j]) * b[j];
            bb += double(b[j]) * b[j];
        }
        const double cosine = ab / std::sqrt(aa * bb);
        if (!std::isfinite(cosine)) return -1;
        result = std::min(result, cosine);
    }
    return result;
}

} // namespace sample
