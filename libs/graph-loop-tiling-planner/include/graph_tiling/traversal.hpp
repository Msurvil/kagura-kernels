#pragma once

#include "graph_tiling/planner.hpp"

#include <algorithm>

namespace graph_tiling {

struct Block {
    Tile begin;
    Tile end; // Exclusive on every axis.
};

namespace detail {

// Clip before adding so that the last increment also works at UINT32_MAX.
constexpr std::uint32_t stop(std::uint32_t pos, std::uint32_t step, std::uint32_t limit) {
    return pos + (std::min)(step, limit - pos);
}

template<class Visitor>
void walk(const Plan& plan, std::size_t level, std::size_t target, Block box, Visitor& visit) {
    const Tile step = plan.levels[level].blocked.tile;
    const Tile lo = box.begin, hi = box.end;
    Tile p{}, q{};
    for (p.h = lo.h; p.h < hi.h; p.h = q.h) {
        q.h = detail::stop(p.h, step.h, hi.h);
        for (p.w = lo.w; p.w < hi.w; p.w = q.w) {
            q.w = detail::stop(p.w, step.w, hi.w);
            for (p.n = lo.n; p.n < hi.n; p.n = q.n) {
                q.n = detail::stop(p.n, step.n, hi.n);
                for (p.k = lo.k; p.k < hi.k; p.k = q.k) {
                    q.k = detail::stop(p.k, step.k, hi.k);
                    if (level > target) {
                        detail::walk(plan, level - 1, target, {p, q}, visit);
                    } else {
                        visit(Block{p, q});
                    }
                }
            }
        }
    }
}

} // namespace detail

// Visit blocks in execution order, descending from L3 to the requested level.
template<class Visitor>
void for_each_tile(const Plan& plan, Visitor&& visit, std::size_t level = 0) {
    if (!plan || level >= plan.levels.size()) return;
    for (const auto& entry : plan.levels) {
        const auto t = entry.blocked.tile;
        if (!t.h || !t.w || !t.n || !t.k) return;
    }
    detail::walk(plan, plan.levels.size() - 1, level, {{}, plan.extent}, visit);
}

} // namespace graph_tiling
