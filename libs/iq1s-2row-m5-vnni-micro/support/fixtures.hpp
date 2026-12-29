// SPDX-License-Identifier: MIT
#pragma once
#include <iq1s/iq1s.hpp>
#include <algorithm>
#include <cmath>
#include <vector>

namespace fixtures {
using namespace iq1s;
struct Random {
    std::uint32_t state;
    std::uint32_t next() {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        return state;
    }
    void fill(std::span<BlockIQ1S> blocks) {
        for (auto& w : blocks) {
            w.d = static_cast<std::uint16_t>(0x1400 + (next() & 1023));
            for (auto& q : w.qs) q = static_cast<std::uint8_t>(next());
            for (auto& h : w.qh) h = static_cast<std::uint16_t>(next());
        }
    }
    void fill(std::span<float> values) {
        for (auto& x : values) x = static_cast<float>(next() >> 8) * 0x1p-23f - 1.0f;
    }
};

struct Expert {
    std::size_t h, i;
    std::vector<BlockIQ1S> w13, w2;
    Expert(std::size_t hidden, std::size_t intermediate, Random& rng)
        : h(hidden), i(intermediate), w13(2*i*blocks_for(h)), w2(h*blocks_for(i)) {
        rng.fill(w13);
        rng.fill(w2);
    }
    ExpertView view() const { return {{w13,2*i,h}, {w2,h,i}}; }
    std::size_t bytes() const { return (w13.size()+w2.size()) * sizeof(BlockIQ1S); }
};

struct Buffers {
    std::vector<float> input, hidden, output;
    std::vector<Q8_K> q;
    Buffers(std::size_t h, std::size_t i, std::size_t m, Random& rng)
        : input(m*h), hidden(m*i), output(m*h), q(m*blocks_for(std::max(h,i))) {
        rng.fill(input);
    }
    Scratch scratch() { return {q,hidden}; }
};

inline double cosine(std::span<const float> a, std::span<const float> b) {
    if (a.size() != b.size()) return -1;
    double aa = 0, ab = 0, bb = 0;
    for (std::size_t j = 0; j < a.size(); ++j) {
        const double x = a[j], y = b[j];
        aa += x*x;
        ab += x*y;
        bb += y*y;
    }
    if (aa == 0 || bb == 0) return aa == bb ? 1 : 0;
    return ab / std::sqrt(aa * bb);
}
} // namespace fixtures
