// SPDX-License-Identifier: MIT
#pragma once

#include "fused_swiglu/moe.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace fixtures {

namespace fs = fused_swiglu;

struct Sequence {
    std::uint32_t state = 0x3451ab23u;
    std::uint32_t next() {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        return state;
    }

    void fill(fs::BlockIQ2XXS& b) {
        b.d = fs::to_half(float(1 + next() % 4) / 4096.f);
        for (auto& group : b.groups) {
            for (auto& code : group.grid) code = std::uint8_t(next());
            group.low = std::uint16_t(next());
            group.high = std::uint16_t(next());
        }
    }
    void fill(fs::BlockIQ1S& b) {
        b.d = fs::to_half(float(1 + next() % 4) / 512.f);
        for (auto& code : b.qs) code = std::uint8_t(next());
        for (auto& high : b.qh) high = std::uint16_t(next());
    }
};

template<class Block>
struct Packed {
    std::vector<Block> w13;
    std::vector<Block> w2;

    Packed(fs::Shape shape, Sequence& seq)
        : w13(2 * shape.matrix_blocks()), w2(shape.matrix_blocks()) {
        for (auto& b : w13) seq.fill(b);
        for (auto& b : w2) seq.fill(b);
    }
    fs::ExpertView view() const { return fs::bind<Block>(w13, w2); }
};

enum class Routing { core, dynamic, mixed };

inline fs::Plan route(fs::Shape s, fs::ExpertView core, fs::ExpertView dynamic, Routing routing) {
    fs::LruEntry entries[1]{};
    const fs::DualSlotTable table(1, entries);
    const fs::ExpertView slots[] = {core, dynamic};
    std::size_t routes[fs::max_tokens]{};
    for (int t = 0; t < s.m; ++t) {
        routes[t] = routing == Routing::dynamic || (routing == Routing::mixed && t % 2);
    }
    const auto result = fs::make_plan(s, table, slots, {routes, std::size_t(s.m)});
    if (!result) throw std::runtime_error("invalid fixture plan");
    return *result;
}

struct Data {
    Sequence seq;
    Packed<fs::BlockIQ2XXS> core;
    Packed<fs::BlockIQ1S> dynamic;
    std::vector<float> x;

    explicit Data(fs::Shape s) : core(s, seq), dynamic(s, seq), x(s.io_size()) {
        for (auto& value : x) value = float(int(seq.next() % 2049) - 1024) / 1024.f;
    }
    fs::Plan plan(fs::Shape s, Routing r) const { return route(s, core.view(), dynamic.view(), r); }
};

// Check each token separately so a bad route cannot hide in the batch norm.
inline double min_cosine(fs::Input a, fs::Input b, int width) {
    if (width <= 0 || a.empty() || a.size() != b.size() || a.size() % width) return -1;
    double minimum = 1;
    for (std::size_t row = 0; row < a.size(); row += width) {
        double aa = 0, bb = 0, ab = 0;
        for (int k = 0; k < width; ++k) {
            const double x = a[row + k], y = b[row + k];
            aa += x * x;
            bb += y * y;
            ab += x * y;
        }
        const double cosine = ab / std::sqrt(aa * bb);
        if (!std::isfinite(cosine)) return -1;
        minimum = std::min(minimum, cosine);
    }
    return minimum;
}

inline double relative_error(fs::Input a, fs::Input b) {
    if (a.size() != b.size()) return 1;
    double norm = 0, error = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        const double delta = double(a[i]) - b[i];
        norm += double(a[i]) * a[i];
        error += delta * delta;
    }
    return std::sqrt(error / norm);
}

} // namespace fixtures
