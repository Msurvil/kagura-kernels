// SPDX-License-Identifier: MIT
#include "model.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <optional>
#include <unordered_map>
#include <utility>

namespace moe_kld {
namespace {
using namespace detail;

// Reserve min_dyn first. With x additional residents and h high slots,
// 0 <= h <= x <= E - min_dyn and incremental cost = b*x + (a-b)*h.
struct Grid {
    Bytes a;
    Bytes b;
    Bytes capacity;
};

// Flat routing gives every resident the same coverage gain. The DP for
// exactly H high slots then has only one relevant quality value per H.
// Each layer contributes n equal increments s[l]/E, so the max-plus
// convolution of these rows is the prefix sum of their sorted increments.
std::vector<Slots> flat_rows(const Model& m, Grid g) {
    const auto layers = m.prefix.size();
    const auto n = m.experts - m.p.min_dyn;
    std::vector<std::size_t> order(layers);
    std::iota(order.begin(), order.end(), std::size_t{0});
    const auto& sensitivity = m.p.delta_kld;
    std::stable_sort(order.begin(), order.end(), [&](auto i, auto j) {
        return sensitivity[i] > sensitivity[j];
    });

    Score best{-1, 0};
    std::size_t best_hi = 0, best_lo = 0;
    Real full_quality = 0;
    for (std::size_t h = 0; h <= std::min<Bytes>(layers * n, g.capacity / g.a); ++h) {
        Real quality = full_quality;
        if (h > 0) {
            const auto layer = order[(h - 1) / n];
            if (sensitivity[layer] == 0) {
                break; // A low slot covers the same mass at no greater cost.
            }
            const auto count = (h - 1) % n + 1;
            quality += sensitivity[layer] * m.prefix[layer][count];
            if (count == n) {
                full_quality = quality;
            }
        }
        const auto extra = std::min<Bytes>(layers * n - h, (g.capacity - h * g.a) / g.b);
        const Real hit = static_cast<Real>(layers * m.p.min_dyn + h + extra) / m.experts;
        const Score score = m.weighted(quality, hit);
        if (score > best) {
            best = score;
            best_hi = h;
            best_lo = static_cast<std::size_t>(extra);
        }
    }
    std::vector<Slots> slots(layers);
    for (const auto l : order) {
        const auto hi = std::min(best_hi, n);
        const auto lo = std::min(best_lo, n - hi);
        slots[l] = {hi, m.p.min_dyn + lo};
        best_hi -= hi;
        best_lo -= lo;
    }
    return slots;
}

// Estimate a shadow price from fractional marginal gains. At each rank,
// buying coverage permits an upgrade. Bundle them if the upgrade is denser.
// Any nonnegative price gives a valid upper bound, even with tied densities.
Real estimate_price(const Model& m, Grid grid) {
    struct Segment {
        Real density;
        Bytes units;
    };
    std::vector<Segment> segments;
    const auto [a, b, capacity] = grid;
    const auto floor = m.p.min_dyn;
    segments.reserve(2 * m.prefix.size() * (m.experts - floor));
    for (std::size_t l = 0; l < m.prefix.size(); ++l) {
        const auto& mass = m.prefix[l];
        for (std::size_t j = 1; j <= m.experts - floor; ++j) {
            const Real q = static_cast<Real>(m.weights.w_qual) * m.p.delta_kld[l] *
                           (mass[j] - mass[j - 1]);
            const Real v = m.weights.w_speed * (mass[floor + j] - mass[floor + j - 1]);
            if (a == b || q / (a - b) >= v / b) {
                segments.push_back({(q + v) / a, a});
            } else {
                segments.push_back({v / b, b});
                segments.push_back({q / (a - b), a - b});
            }
        }
    }
    std::sort(segments.begin(), segments.end(), [](const auto& lhs, const auto& rhs) {
        return lhs.density > rhs.density;
    });
    Bytes left = capacity;
    for (auto [density, units] : segments) {
        if (units > left) {
            return density;
        }
        left -= units;
    }
    return 0;
}

struct Choice {
    Bytes cost;
    Slots slots;
    Score score;
    Real loss;
};

// Reduced value = utility - price * cost. Prefix maxima over h let us
// bound a whole group of choices for fixed x in constant time.
struct LayerCurve {
    std::vector<Real> quality, best_quality, speed;
    std::size_t active;
    Real maximum = 0;

    LayerCurve(const Model& m, Grid g, Real price, std::size_t l) {
        const auto floor = m.p.min_dyn;
        const auto n = m.experts - floor;
        const auto& row = m.p.frequencies[l];
        active = static_cast<std::size_t>(std::find(row.begin(), row.end(), 0) - row.begin());
        const auto max_h = m.p.delta_kld[l] == 0 ? 0 : std::min<Bytes>(std::min(active, n), g.capacity / g.a);
        const auto max_x = std::min<Bytes>(std::min(active, n), g.capacity / g.b);
        const auto& mass = m.prefix[l];
        quality.reserve(static_cast<std::size_t>(max_h) + 1);
        best_quality.reserve(static_cast<std::size_t>(max_h) + 1);
        speed.reserve(static_cast<std::size_t>(max_x) + 1);
        for (std::size_t h = 0; h <= max_h; ++h) {
            quality.push_back(m.weights.w_qual * (m.p.delta_kld[l] * mass[h]) -
                              price * (h * (g.a - g.b)));
            best_quality.push_back(std::max(quality.back(), h ? best_quality.back() : Real{0}));
        }
        for (std::size_t x = 0; x <= max_x; ++x) {
            speed.push_back(m.weights.w_speed * mass[floor + x] - price * (x * g.b));
            maximum = std::max(maximum, speed.back() + best_quality[hi_limit(x, g)]);
        }
    }

    std::size_t hi_limit(std::size_t x, Grid g) const {
        const auto limit = std::min(x, quality.size() - 1);
        if (g.a == g.b) {
            return limit;
        }
        return static_cast<std::size_t>(
            std::min<Bytes>(limit, (g.capacity - x * g.b) / (g.a - g.b)));
    }

    std::vector<Choice> choices(const Model& m, Grid g, std::size_t l, Real limit) const {
        std::vector<Choice> choices;
        for (std::size_t x = 0; x < speed.size(); ++x) {
            const auto last = hi_limit(x, g);
            if (maximum - (speed[x] + best_quality[last]) > limit) {
                continue;
            }
            // Beyond the last positive rank, any extra low slot is dominated.
            // At equal tier costs the largest useful h dominates smaller h.
            const auto first = m.p.min_dyn + x > active ? x : (g.a == g.b ? last : 0);
            for (std::size_t h = first; h <= last; ++h) {
                const auto loss = maximum - (speed[x] + quality[h]);
                if (loss <= limit) {
                    const Slots slots{h, m.p.min_dyn + x - h};
                    choices.push_back({x * g.b + h * (g.a - g.b), slots, m.score(l, slots), loss});
                }
            }
        }
        std::sort(choices.begin(), choices.end(), [](const auto& lhs, const auto& rhs) {
            if (lhs.loss != rhs.loss) {
                return lhs.loss < rhs.loss;
            }
            if (lhs.cost != rhs.cost) {
                return lhs.cost < rhs.cost;
            }
            return lhs.slots.hi < rhs.slots.hi;
        });
        return choices;
    }
};

struct State {
    Bytes cost;
    Score score;
    Real loss;
    std::size_t previous;
    Slots slots;
};

using Row = std::vector<State>;

// Temporary cost -> row index. Sparse indexing avoids byte-sized arrays for
// nearly coprime slot costs. Neither path rounds or buckets distinct costs.
class CostIndex {
    static constexpr Bytes dense_limit = 1'000'000;
    Bytes base;
    std::vector<std::size_t> dense;
    std::unordered_map<Bytes, std::size_t> sparse;

public:
    CostIndex(Bytes first, Bytes last) : base(first) {
        if (last - first < dense_limit) {
            dense.resize(static_cast<std::size_t>(last - first + 1));
        }
    }
    std::size_t& operator[](Bytes cost) {
        return dense.empty() ? sparse[cost] : dense[static_cast<std::size_t>(cost - base)];
    }
};

Row advance(const Row& previous, const std::vector<Choice>& choices, Bytes capacity, Real limit) {
    const auto [cheapest, dearest] = std::minmax_element(
        choices.begin(), choices.end(), [](const auto& a, const auto& b) { return a.cost < b.cost; });
    if (cheapest->cost > capacity - previous.front().cost) {
        return {};
    }
    const Bytes first = previous.front().cost + cheapest->cost;
    const Bytes last = previous.back().cost + std::min(capacity - previous.back().cost, dearest->cost);
    CostIndex index(first, last);
    Row row;
    for (std::size_t i = 0; i < previous.size(); ++i) {
        const auto& from = previous[i];
        for (const auto& choice : choices) {
            const Real loss = from.loss + choice.loss;
            if (loss > limit) {
                break; // Choices are ordered by increasing loss.
            }
            if (choice.cost > capacity - from.cost) {
                continue;
            }
            const Bytes cost = from.cost + choice.cost;
            const Score score = from.score + choice.score;
            auto& position = index[cost]; // One-based, zero means unreachable.
            if (!position) {
                row.push_back({cost, score, loss, i, choice.slots});
                position = row.size();
            } else if (score > row[position - 1].score) {
                row[position - 1] = {cost, score, loss, i, choice.slots};
            }
        }
    }
    std::sort(row.begin(), row.end(), [](const auto& a, const auto& b) { return a.cost < b.cost; });
    // A cheaper prefix with equal or better score admits every same suffix.
    std::size_t kept = 0;
    for (const auto& state : row) {
        if (!kept || state.score > row[kept - 1].score) {
            row[kept++] = state;
        }
    }
    row.resize(kept);
    return row;
}

std::optional<std::vector<Slots>> run_dp(const Model& m, Grid g,
                                         const std::vector<LayerCurve>& curves,
                                         Real limit, Real target) {
    std::vector<Row> rows(curves.size() + 1);
    rows[0].push_back({});
    for (std::size_t l = 0; l < curves.size(); ++l) {
        const auto choices = curves[l].choices(m, g, l, limit);
        rows[l + 1] = advance(rows[l], choices, g.capacity, limit);
        if (rows[l + 1].empty()) {
            return std::nullopt;
        }
    }
    if (rows.back().back().score.utility < target) {
        return std::nullopt;
    }
    std::vector<Slots> slots(curves.size());
    std::size_t i = rows.back().size() - 1;
    for (std::size_t l = curves.size(); l > 0; --l) {
        const auto& state = rows[l][i];
        slots[l - 1] = state.slots;
        i = state.previous;
    }
    return slots;
}

} // namespace

Allocation solve_exact_dp(const Problem& p, Weights w) {
    const Model m(p, w);
    const Bytes unit = std::gcd(p.bytes_hi, p.bytes_lo);
    const Grid g{p.bytes_hi / unit, p.bytes_lo / unit, m.free_bytes / unit};
    if (g.capacity < g.b || p.min_dyn == m.experts || (w.w_qual == 0 && w.w_speed == 0)) {
        return m.report(std::vector<Slots>(m.prefix.size(), {0, p.min_dyn}));
    }
    if (std::all_of(p.frequencies.begin(), p.frequencies.end(),
                    [](const auto& row) { return row.front() == row.back(); })) {
        return m.report(flat_rows(m, g));
    }
    const auto price = estimate_price(m, g);
    Real upper = price * g.capacity;
    std::vector<LayerCurve> curves;
    curves.reserve(m.prefix.size());
    for (std::size_t l = 0; l < m.prefix.size(); ++l) {
        upper += curves.emplace_back(m, g, price, l).maximum;
    }

    // For any feasible table:
    // upper - utility = sum(loss_l) + price * unused_capacity >= sum(loss_l).
    // Search a narrow loss window first. Accept ONLY if we reached its lower
    // utility bound. Widen to unrestricted DP if needed. Roundoff padding
    // enlarges the search, never the acceptance threshold.
    const Real padding = 64 * std::numeric_limits<Real>::epsilon() * (curves.size() + 1) * upper;
    Real window = price * g.a / 32;
    for (;;) {
        const bool full = window >= upper || !std::isfinite(upper);
        const Real limit = full ? std::numeric_limits<Real>::infinity() : window + padding;
        auto slots = run_dp(m, g, curves, limit, full ? 0 : upper - window);
        if (slots) {
            return m.report(*slots);
        }
        window = std::max({window * 2, padding, std::numeric_limits<Real>::min()});
    }
}

} // namespace moe_kld
