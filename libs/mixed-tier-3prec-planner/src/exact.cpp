#include "internal.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace moe {
namespace {

using Sizes = std::array<Bytes, 3>;

struct Grid {
    Sizes size;
    Bytes fast;
    Bytes host;
};

Grid discretize(const Problem& problem, const detail::Layout& layout, Bytes quantum) {
    if (!quantum) {
        throw std::invalid_argument("zero byte quantum");
    }
    Sizes sizes;
    Bytes unit = 0;
    for (std::size_t i = 0; i < sizes.size(); ++i) {
        sizes[i] = 1 + (problem.precisions[i].bytes - 1) / quantum;
        unit = std::gcd(unit, sizes[i]);
    }
    for (auto& size : sizes) {
        size /= unit;
    }
    Grid grid{sizes, layout.fast / quantum / unit, layout.host / quantum / unit};
    detail::check_capacity(grid.fast, grid.host, sizes.back(), layout.count);
    return grid;
}

struct Row {
    std::array<double, 3> distortion;
    double probability;
    double penalty; // Host penalty divided by a common objective scale.
};

struct Prices {
    double fast;
    double host;
};

// Maximize the separable lower bound approximately. Express the fast price
// as base + premium. At a fixed premium the base price controls total volume,
// so two nested monotone searches suffice. Any nonnegative prices are valid
// for pruning, even if the search lands on the wrong side of a tie.
Prices estimate_prices(const Grid& grid, const std::vector<Row>& rows, double scale) {
    struct Volume { double total = 0, fast = 0; };
    struct Adjusted {
        std::array<double, 3> cost;
        double penalty;
    };
    std::vector<Adjusted> adjusted(rows.size());
    const double capacity = static_cast<double>(grid.fast) + static_cast<double>(grid.host);
    const double fast = static_cast<double>(grid.fast);
    const double size[] = {static_cast<double>(grid.size[0]), static_cast<double>(grid.size[1]),
                           static_cast<double>(grid.size[2])};
    double max_premium = 0;
    for (const auto& row : rows) {
        max_premium = std::max(max_premium, row.penalty / size[2]);
    }
    auto price_at = [&](double premium) {
        for (std::size_t i = 0; i < rows.size(); ++i) {
            const auto& row = rows[i];
            adjusted[i].penalty = row.penalty;
            for (std::size_t p = 0; p < 3; ++p) {
                adjusted[i].cost[p] = row.distortion[p] / scale +
                                      std::min(premium * size[p], row.penalty);
            }
        }
        auto demand = [&](double base) {
            Volume volume;
            for (const auto& a : adjusted) {
                const double high = a.cost[0] + base * size[0];
                const double mid = a.cost[1] + base * size[1];
                const double low = a.cost[2] + base * size[2];
                const auto bytes = low <= std::min(high, mid) ? size[2] :
                                   (mid <= high ? size[1] : size[0]);
                volume.total += bytes;
                if (premium * bytes <= a.penalty) {
                    volume.fast += bytes;
                }
            }
            return volume;
        };
        double left = 0, right = 2;
        Volume above = demand(left);
        if (above.total <= capacity) {
            return std::pair{0.0, above.fast};
        }
        Volume below = demand(right);
        for (int step = 0; step < 42; ++step) {
            const double base = (left + right) / 2;
            auto v = demand(base);
            if (v.total > capacity) {
                left = base;
                above = v;
            } else {
                right = base;
                below = v;
            }
        }
        // Interpolate across a jump in demand at a precision breakpoint.
        const double mix = above.total > below.total ?
                           (capacity - below.total) / (above.total - below.total) : 0;
        return std::pair{right, below.fast + mix * (above.fast - below.fast)};
    };

    double lo = 0, hi = max_premium;
    auto [base, demand] = price_at(0);
    if (hi == 0 || demand <= fast) {
        return {base, base};
    }
    for (int step = 0; step < 42; ++step) {
        const double premium = (lo + hi) / 2;
        const auto [price, volume] = price_at(premium);
        base = price;
        if (volume > fast) {
            lo = premium;
        } else {
            hi = premium;
        }
    }
    return {base + hi, base};
}

struct Option {
    Assignment assignment;
    Bytes fast;
    Bytes host;
    double excess;
};

struct Group {
    std::array<Option, 6> options{};
    std::size_t count = 0;
};

std::vector<Group> make_groups(const Grid& grid, const std::vector<Row>& rows,
                               double scale, Prices prices) {
    std::vector<Group> groups(rows.size());
    for (std::size_t i = 0; i < rows.size(); ++i) {
        const auto& row = rows[i];
        auto& group = groups[i];
        double minimum = std::numeric_limits<double>::infinity();
        for (std::size_t p = 0; p < 3; ++p) {
            // Discard weaker choices at the same size and wasteful choices
            // with exactly the same quality as a smaller representation.
            if (p && grid.size[p] == grid.size[p - 1]) {
                continue;
            }
            bool wasteful = false;
            for (auto q = p + 1; q < 3; ++q) {
                wasteful |= grid.size[q] < grid.size[p] && row.distortion[p] == row.distortion[q];
            }
            if (wasteful) {
                continue;
            }
            const auto bytes = grid.size[p];
            for (Tier tier : {Tier::FastTier, Tier::HostTier}) {
                const bool fast = tier == Tier::FastTier;
                if (bytes > (fast ? grid.fast : grid.host)) {
                    continue;
                }
                double cost = row.distortion[p] / scale + (fast ? 0 : row.penalty) +
                              (fast ? prices.fast : prices.host) * static_cast<double>(bytes);
                minimum = std::min(minimum, cost);
                group.options[group.count++] = {
                    {static_cast<Precision>(p), tier}, fast ? bytes : 0, fast ? 0 : bytes, cost};
            }
        }
        for (std::size_t j = 0; j < group.count; ++j) {
            group.options[j].excess -= minimum;
        }
        // Smallest excess comes first, so each pass can skip costly choices.
        for (std::size_t j = 1; j < group.count; ++j) {
            for (std::size_t k = j; k > 0 && group.options[k].excess < group.options[k - 1].excess; --k) {
                std::swap(group.options[k], group.options[k - 1]);
            }
        }
    }
    return groups;
}

struct State {
    Bytes fast = 0, host = 0;
    long double distortion = 0, misses = 0;
    double excess = 0;
};

bool better(const State& a, const State& b, double lambda) {
    const auto difference = (a.distortion - b.distortion) + lambda * (a.misses - b.misses);
    if (difference != 0) {
        return difference < 0;
    }
    return std::tie(a.distortion, a.misses) < std::tie(b.distortion, b.misses);
}

struct Link {
    std::uint32_t previous;
    Assignment choice;
};

// One translated, sorted stream of (fast, host) keys per choice. Merge the
// streams and keep a single best prefix per key, recording only its parent.
void advance(const Row& row, const Group& group, const Grid& grid, double lambda,
             double limit, const std::vector<State>& current, std::vector<State>& next,
             std::vector<Link>& history) {
    std::array<std::size_t, 6> cursors{};
    next.clear();
    history.reserve(current.size() + group.count);
    for (;;) {
        std::optional<State> best;
        Link parent{};
        for (std::size_t j = 0; j < group.count; ++j) {
            const auto& option = group.options[j];
            if (option.excess > limit) {
                break;
            }
            auto& k = cursors[j];
            while (k < current.size()) {
                const auto& state = current[k];
                if (option.fast <= grid.fast - state.fast &&
                    option.host <= grid.host - state.host &&
                    state.excess + option.excess <= limit) {
                    break;
                }
                ++k;
            }
            if (k == current.size()) {
                continue;
            }
            State candidate = current[k];
            candidate.fast += option.fast;
            candidate.host += option.host;
            candidate.distortion += row.distortion[detail::index(option.assignment.precision)];
            candidate.misses += option.host ? row.probability : 0;
            candidate.excess += option.excess;
            auto key = [](const State& s) { return std::pair{s.fast, s.host}; };
            if (!best || key(candidate) < key(*best) ||
                (key(candidate) == key(*best) && better(candidate, *best, lambda))) {
                best = candidate;
                parent = {static_cast<std::uint32_t>(k), option.assignment};
            }
        }
        if (!best) {
            return;
        }
        for (std::size_t j = 0; j < group.count && group.options[j].excess <= limit; ++j) {
            auto& k = cursors[j];
            if (k < current.size() && current[k].fast + group.options[j].fast == best->fast &&
                current[k].host + group.options[j].host == best->host) {
                ++k;
            }
        }
        if (next.size() == std::numeric_limits<std::uint32_t>::max()) {
            throw std::length_error("DP row exceeds the backpointer index range");
        }
        next.push_back(*best);
        history.push_back(parent);
    }
}

std::optional<Plan> search(Grid grid, const std::vector<Row>& rows,
                           const std::vector<Group>& groups, Prices prices,
                           double lambda, double width, double tolerance) {
    const double limit = width + tolerance;
    Plan plan;
    plan.assignments.resize(rows.size());
    std::vector<std::size_t> active;
    for (std::size_t i = 0; i < rows.size(); ++i) {
        const auto& group = groups[i];
        if (group.count > 1 && group.options[1].excess <= limit) {
            active.push_back(i);
            continue;
        }
        // A single admissible choice contributes a constant to every path.
        const auto& only = group.options[0];
        if (only.fast > grid.fast || only.host > grid.host) {
            return std::nullopt;
        }
        grid.fast -= only.fast;
        grid.host -= only.host;
        plan.assignments[i] = only.assignment;
    }

    std::vector<std::vector<Link>> history(active.size());
    std::vector<State> current(1), next;
    for (std::size_t k = 0; k < active.size(); ++k) {
        const auto i = active[k];
        advance(rows[i], groups[i], grid, lambda, limit, current, next, history[k]);
        if (next.empty()) {
            return std::nullopt;
        }
        current.swap(next);
    }

    std::size_t best = 0;
    for (std::size_t i = 1; i < current.size(); ++i) {
        if (better(current[i], current[best], lambda)) {
            best = i;
        }
    }
    const State& winner = current[best];
    // Objective minus the dual bound equals accumulated excess plus the
    // prices of unused capacity. Every omitted path exceeds the search width.
    const double gap = winner.excess +
                       prices.fast * static_cast<double>(grid.fast - winner.fast) +
                       prices.host * static_cast<double>(grid.host - winner.host);
    if (gap > width) {
        return std::nullopt;
    }
    for (auto k = active.size(); k > 0; --k) {
        const auto& link = history[k - 1][best];
        plan.assignments[active[k - 1]] = link.choice;
        best = link.previous;
    }
    return plan;
}

} // namespace

Plan solve_exact(const Problem& problem, double lambda, Bytes quantum_bytes) {
    detail::check_lambda(lambda);
    const auto layout = detail::inspect(problem);
    const auto grid = discretize(problem, layout, quantum_bytes);
    const auto items = detail::flatten(problem, layout);
    std::vector<Row> rows(items.size());
    double scale = 0;
    for (std::size_t i = 0; i < rows.size(); ++i) {
        auto& row = rows[i];
        row.probability = items[i].probability;
        row.penalty = lambda * row.probability;
        for (std::size_t p = 0; p < 3; ++p) {
            row.distortion[p] = items[i].loss(problem.precisions[p]);
        }
        scale = std::max({scale, row.distortion.back(), row.penalty});
    }
    if (scale == 0) {
        scale = 1;
    }
    for (auto& row : rows) {
        row.penalty /= scale;
    }

    const Prices prices = estimate_prices(grid, rows, scale);
    const auto groups = make_groups(grid, rows, scale, prices);
    const double bound = 2 * static_cast<double>(rows.size()) +
                         prices.fast * static_cast<double>(grid.fast) +
                         prices.host * static_cast<double>(grid.host);
    const double tolerance = 128 * std::numeric_limits<double>::epsilon() * bound;
    double width = 0;
    for (;;) {
        auto plan = search(grid, rows, groups, prices, lambda, width, tolerance);
        if (plan) {
            evaluate(problem, *plan);
            return std::move(*plan);
        }
        if (std::isinf(width)) {
            throw std::logic_error("no feasible path in full DP");
        }
        width = width == 0 ? std::max(tolerance, prices.fast * 0.001) : width * 8;
        if (width >= bound) {
            width = std::numeric_limits<double>::infinity();
        }
    }
}

} // namespace moe
