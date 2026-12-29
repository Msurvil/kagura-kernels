#include "detail.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>

namespace qmse {
namespace {

constexpr double fraction = 2.0 - std::numbers::phi_v<double>;

struct Sample {
    double p;
    double cost;
    double mse;
};

bool better(Sample a, Sample b) noexcept {
    if (a.cost != b.cost) return a.cost < b.cost;
    if (a.mse != b.mse) return a.mse < b.mse;
    return a.p > b.p;
}

struct Search {
    const detail::Group& group;
    const Options& options;
    Result& result;
    double tolerance;

    Sample sample(double p) const noexcept {
        const Trial trial = detail::score(group, options, p);
        ++result.evaluations;
        // With pure MSE the incumbent already enforces the bound. Keep the
        // other scores finite so Brent can use them in its quadratic fit.
        const bool feasible = options.cosine_weight == 0.0 || !options.protect_mse ||
                              trial.mse <= result.baseline.mse;
        const double cost = feasible ? trial.objective : std::numeric_limits<double>::infinity();
        const Sample s{p, cost, trial.mse};
        const Trial& best = result.best;
        if (better(s, {best.ratio, best.objective, best.mse})) result.best = trial;
        return s;
    }

    double grid(int i) const noexcept {
        if (i == options.grid_intervals) return 1.0;
        return options.p_min + (1.0 - options.p_min) * (double(i) / options.grid_intervals);
    }

    bool golden(double lo, double hi) const noexcept {
        if (hi - lo <= tolerance) return true;
        Sample left = sample(lo + fraction * (hi - lo));
        Sample right = sample(hi - fraction * (hi - lo));
        for (;;) {
            const bool keep_left = better(left, right);
            if (keep_left) hi = right.p;
            else lo = left.p;
            ++result.iterations;
            if (hi - lo <= tolerance) return true;
            if (result.iterations == options.max_iterations) return false;
            if (keep_left) {
                right = left;
                left = sample(lo + fraction * (hi - lo));
            } else {
                left = right;
                right = sample(hi - fraction * (hi - lo));
            }
        }
    }

    bool brent(double lo, double hi, Sample x) const noexcept {
        Sample w = x, v = x;
        double span = 0.0, move = 0.0;
        const double margin = tolerance * 0.25;
        while (hi - lo > tolerance) {
            if (result.iterations == options.max_iterations) return false;
            ++result.iterations;
            const double mid = (lo + hi) * 0.5;
            const double limit = 0.5 * std::abs(span);
            span = move;
            bool interpolate = false;
            // Fit through the incumbent and its two recent alternatives. Reject
            // flat fits, infeasible samples and steps that leave the bracket.
            if (limit > margin && x.p != w.p && w.p != v.p && v.p != x.p &&
                std::isfinite(w.cost) && std::isfinite(v.cost)) {
                const double a = (x.p - w.p) * (x.cost - v.cost);
                const double b = (x.p - v.p) * (x.cost - w.cost);
                if (a != b) {
                    const double d = ((x.p - w.p) * a - (x.p - v.p) * b) / (2.0 * (b - a));
                    if (std::abs(d) < limit && x.p + d > lo && x.p + d < hi) {
                        move = d;
                        if (x.p + d < lo + margin || x.p + d > hi - margin) {
                            move = std::copysign(margin, mid - x.p);
                        }
                        interpolate = true;
                    }
                }
            }
            if (!interpolate) {
                span = (x.p < mid ? hi : lo) - x.p;
                move = fraction * span;
            }
            if (std::abs(move) < margin) {
                move = std::copysign(margin, move == 0.0 ? mid - x.p : move);
            }
            const Sample u = sample(x.p + move);
            if (better(u, x)) {
                if (u.p < x.p) hi = x.p;
                else lo = x.p;
                v = w;
                w = x;
                x = u;
            } else {
                if (u.p < x.p) lo = u.p;
                else hi = u.p;
                if (w.p == x.p || better(u, w)) {
                    v = w;
                    w = u;
                } else if (v.p == x.p || v.p == w.p || better(u, v)) {
                    v = u;
                }
            }
        }
        return true;
    }
};

} // namespace

Result optimize(std::span<const float> values, const Options& options,
                std::span<const float> importance) noexcept {
    Result result;
    detail::Group group{};
    result.status = detail::prepare(group, values, importance, options);
    if (result.status != Status::ok) return result;

    result.backend = group.backend;
    result.baseline = detail::score(group, options, 1.0);
    result.best = result.baseline;
    result.evaluations = 1;
    if (result.baseline.mse == 0.0 || options.p_min == 1.0) {
        result.converged = true;
        return result;
    }

    // A quantization objective can have many local minima. Retain every
    // improvement, even if the subsequent refinement misses that basin.
    const Search search{group, options, result,
                        std::max(options.tolerance, 16 * std::numeric_limits<double>::epsilon())};
    const int count = options.grid_intervals;
    int winner = count;
    Sample seed{1.0, result.baseline.objective, result.baseline.mse};
    for (int i = 0; i < count; ++i) {
        const Sample candidate = search.sample(search.grid(i));
        if (better(candidate, seed)) {
            seed = candidate;
            winner = i;
        }
    }
    const double lo = search.grid(std::max(0, winner - 1));
    const double hi = search.grid(std::min(count, winner + 1));
    result.converged = options.method == Method::golden_section
        ? search.golden(lo, hi) : search.brent(lo, hi, seed);
    return result;
}

} // namespace qmse
