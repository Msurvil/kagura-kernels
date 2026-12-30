#include "graph_tiling/planner.hpp"

#include <algorithm>
#include <bit>
#include <initializer_list>
#include <limits>

namespace graph_tiling {
namespace {

using u32 = std::uint32_t;
using u64 = std::uint64_t;
constexpr u64 limit = (std::numeric_limits<u64>::max)();

constexpr u64 ceil_div(u64 x, u64 y) {
    return x / y + (x % y != 0);
}

bool fits(std::initializer_list<u64> factors) {
    u64 product = 1;
    for (u64 factor : factors) {
        if (product > limit / factor) return false;
        product *= factor;
    }
    return true;
}

struct Model {
    Tile full;
    u64 kh, kw, dy, dx;
    u32 lanes; // Elements per cache line.

    u64 patch(Tile t) const {
        return (kh + (t.h - 1) * dy) * (kw + (t.w - 1) * dx);
    }

    u64 output(Tile t) const {
        return u64{t.h} * t.w * ceil_div(t.n, lanes);
    }

    u64 inputs_per_line(Tile t) const {
        return patch(t) + kh * kw * t.n;
    }

    u64 footprint(Tile t) const {
        return output(t) + inputs_per_line(t) * ceil_div(t.k, lanes);
    }

    // Sum each operand separately. Each spatial split repeats the overlap
    // once, even when the final block has only one output position.
    u64 fills(Tile t) const {
        const auto [h, w, n, k] = full;
        const u64 rows = ceil_div(h, t.h), cols = ceil_div(w, t.w);
        const u64 channels = ceil_div(n, t.n);
        const u64 ys = h * dy + rows * (kh - dy);
        const u64 xs = w * dx + cols * (kw - dx);
        const u64 input = ys * xs * channels;
        const u64 weights = rows * cols * kh * kw * n;
        // Sub-line N blocks split a single output line across several tiles.
        const u64 result = u64{h} * w * (std::max)(channels, ceil_div(n, lanes));
        return (input + weights) * ceil_div(k, lanes) + result * ceil_div(k, t.k);
    }

    u64 blocks(Tile t) const {
        return ceil_div(full.h, t.h) * ceil_div(full.w, t.w)
             * ceil_div(full.n, t.n) * ceil_div(full.k, t.k);
    }

    Estimate estimate(Tile t, u32 line_bytes) const {
        return {t, footprint(t) * line_bytes, fills(t)};
    }
};

Status validate(Conv2D op, const CacheHierarchy& cache) {
    const auto [h, w, k, n, r, s, sy, sx, element] = op;
    if (!h || !w || !n || !k || !r || !s || !sy || !sx) return Status::invalid_shape;

    const u32 line = cache.line_bytes;
    const auto& bytes = cache.bytes;
    if (!std::has_single_bit(line) || !cache.usable_percent || cache.usable_percent > 100
        || !bytes[0] || bytes[0] > bytes[1] || bytes[1] > bytes[2]) {
        return Status::invalid_cache;
    }
    if (!std::has_single_bit(element) || element > line) return Status::invalid_element_size;

    const u64 area = u64{r} * s;
    const u64 kl = ceil_div(k, line / element), nl = ceil_div(n, line / element);
    const u64 ih = u64{h - 1} * sy + r, iw = u64{w - 1} * sx + s;
    // Bound all later line arithmetic by the finest supported partition.
    // Storage checks include the gaps between non-overlapping input patches.
    if (area > (limit - 1) / 2 || !fits({h, w, n, kl, 2 * area + 1})
        || !fits({ih, iw, kl, line}) || !fits({n, area, kl, line})
        || !fits({h, w, nl, line})) return Status::overflow;
    return Status::ok;
}

// Split the original h,w,n,k order into the longest fitting runs. Growing
// an outer axis is legal only after every faster axis is complete.
Tile sequential(const Model& model, u64 budget) {
    Tile t{1, 1, 1, 1};
    for (auto axis : {&Tile::k, &Tile::n, &Tile::w, &Tile::h}) {
        u32 lo = 1, hi = model.full.*axis;
        while (lo < hi) {
            const u32 mid = lo + (hi - lo) / 2 + 1;
            t.*axis = mid;
            if (model.footprint(t) <= budget) lo = mid;
            else hi = mid - 1;
        }
        t.*axis = lo;
        if (lo == model.full.*axis) continue;
        if (axis == &Tile::k) t.k -= t.k % model.lanes;
        if (axis == &Tile::n) {
            t.n = lo < model.lanes ? std::bit_floor(lo) : lo - lo % model.lanes;
        }
        break;
    }
    return t;
}

// Every partial parent tile contains a whole number of child tiles. Sample
// densely at first, then double to bound search work on very long axes.
template<class F>
void sizes(u32 length, u32 unit, F consider) {
    for (u64 i = 1; i * unit < length; i = i < 16 ? i + 1 : 2 * i) {
        consider(static_cast<u32>(i * unit));
    }
    consider(length);
}

bool nests(Tile parent, Tile child, Tile full) {
    for (auto axis : {&Tile::h, &Tile::w, &Tile::n, &Tile::k}) {
        if (parent.*axis != full.*axis && parent.*axis % (child.*axis) != 0) return false;
    }
    return true;
}

Tile optimize(const Model& model, Tile child, u64 budget, Tile linear) {
    const Tile full = model.full;
    if (model.footprint(full) <= budget) return full;

    Tile best = child;
    u64 cost = model.fills(child);
    const auto rank = [&](Tile t) {
        const u64 candidate = model.fills(t);
        if (candidate < cost ||
            (candidate == cost && model.blocks(t) < model.blocks(best))) {
            best = t;
            cost = candidate;
        }
    };
    // The exact sequential run can lie between two sampled sizes.
    if (nests(linear, child, full)) rank(linear);

    const u64 k_lines = ceil_div(full.k, model.lanes);
    sizes(full.h, child.h, [&](u32 h) {
        sizes(full.w, child.w, [&](u32 w) {
            const auto consider = [&](u32 n) {
                Tile t{h, w, n, 0};
                const u64 out = model.output(t);
                if (out >= budget) return;

                // At fixed (h,w,n) only output reloads depend on K blocking.
                // Solve for the largest feasible K in one division.
                const u64 lines = (budget - out) / model.inputs_per_line(t);
                t.k = lines >= k_lines ? full.k
                    : static_cast<u32>(lines * model.lanes / child.k * child.k);
                if (t.k) rank(t);
            };

            // Below one line use divisors of the line width. Beyond one
            // line every partial channel block starts at a line boundary.
            u32 unit = child.n;
            while (unit < model.lanes && unit < full.n) {
                consider(unit);
                unit *= 2;
            }
            sizes(full.n, unit, consider);
        });
    });
    return best;
}

} // namespace

Plan solve(Conv2D op, CacheHierarchy cache) noexcept {
    const Status status = validate(op, cache);
    if (status != Status::ok) return Plan{status};

    const Model model{{op.height, op.width, op.out_channels, op.in_channels},
                      op.kernel_h, op.kernel_w,
                      (std::min)(op.stride_h, op.kernel_h),
                      (std::min)(op.stride_w, op.kernel_w),
                      cache.line_bytes / op.element_bytes};
    Plan plan{Status::ok, model.full};
    Tile child{1, 1, 1, (std::min)(model.lanes, model.full.k)};
    for (std::size_t i = 0; i < plan.levels.size(); ++i) {
        const u64 bytes = cache.bytes[i];
        const u64 usable = bytes / 100 * cache.usable_percent
                         + bytes % 100 * cache.usable_percent / 100;
        const u64 budget = usable / cache.line_bytes;
        if (model.footprint(child) > budget) return Plan{Status::insufficient_cache};
        const Tile linear = sequential(model, budget);
        child = optimize(model, child, budget, linear);
        plan.levels[i] = {budget * cache.line_bytes,
                          model.estimate(child, cache.line_bytes),
                          model.estimate(linear, cache.line_bytes)};
    }
    return plan;
}

Plan solve(Matmul op, CacheHierarchy cache) noexcept {
    return solve(Conv2D{1, op.m, op.k, op.n, 1, 1, 1, 1, op.element_bytes}, cache);
}

} // namespace graph_tiling
