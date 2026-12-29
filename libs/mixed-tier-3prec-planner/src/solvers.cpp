#include "internal.hpp"

#include <algorithm>
#include <numeric>
#include <queue>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace moe {
namespace {

std::vector<std::size_t> hottest_first(const std::vector<detail::Item>& items) {
    std::vector<std::size_t> order(items.size());
    std::iota(order.begin(), order.end(), std::size_t{0});
    std::stable_sort(order.begin(), order.end(), [&](auto i, auto j) {
        return items[i].probability > items[j].probability;
    });
    return order;
}

Plan place_uniformly(const std::vector<std::size_t>& order, Precision precision, Bytes fast_count) {
    Plan plan;
    plan.assignments.assign(order.size(), {precision, Tier::HostTier});
    for (std::size_t i = 0; i < fast_count; ++i) {
        plan.assignments[order[i]].tier = Tier::FastTier;
    }
    return plan;
}

constexpr std::size_t code(Assignment a) {
    return 2 * detail::index(a.precision) + (a.tier == Tier::HostTier);
}

constexpr Assignment decode(std::size_t id) {
    return {static_cast<Precision>(id / 2), id % 2 ? Tier::HostTier : Tier::FastTier};
}

struct Move {
    bool free;
    long double density;
    double quality_gain;
    double hit_gain;
    std::size_t item;
    bool operator<(const Move& other) const {
        const auto priority = std::tie(free, density, quality_gain, hit_gain);
        const auto other_priority = std::tie(other.free, other.density, other.quality_gain, other.hit_gain);
        return priority == other_priority ? item > other.item : priority < other_priority;
    }
};

} // namespace

Plan solve_uniform(const Problem& problem, double lambda) {
    detail::check_lambda(lambda);
    const auto layout = detail::inspect(problem);
    const auto order = hottest_first(detail::flatten(problem, layout));
    Plan best;
    Metrics best_metrics;
    for (std::size_t p = 0; p < 3; ++p) {
        const Bytes bytes = problem.precisions[p].bytes;
        const Bytes fast = std::min<Bytes>(layout.fast / bytes, layout.count);
        if (layout.count - fast > layout.host / bytes) {
            continue;
        }
        auto candidate = place_uniformly(order, static_cast<Precision>(p), fast);
        auto metrics = evaluate(problem, candidate);
        auto key = [lambda](const Metrics& m) {
            return std::tuple{m.objective(lambda), m.distortion, m.latency};
        };
        if (best.assignments.empty() || key(metrics) < key(best_metrics)) {
            best = std::move(candidate);
            best_metrics = metrics;
        }
    }
    return best;
}

Plan solve_greedy(const Problem& problem, double lambda) {
    detail::check_lambda(lambda);
    const auto layout = detail::inspect(problem);
    const auto items = detail::flatten(problem, layout);
    const auto low = problem.precisions.back().bytes;
    const auto host = std::min<Bytes>(layout.host / low, layout.count);
    const Bytes fast = layout.count - host;
    const auto order = hottest_first(items);
    auto plan = place_uniformly(order, Precision::P_low, fast);
    Bytes available[] = {layout.fast - fast * low, layout.host - host * low};

    // Each heap has a single source and destination, hence a single capacity
    // test. A migration may make a previously blocked heap affordable again.
    std::array<std::priority_queue<Move>, 36> heaps;
    auto size = [&](std::size_t id) { return problem.precisions[id / 2].bytes; };
    auto required = [&](std::size_t from, std::size_t to) {
        return size(to) - (from % 2 == to % 2 ? size(from) : 0);
    };
    auto enqueue = [&](std::size_t i) {
        const auto from = code(plan.assignments[i]);
        const auto& item = items[i];
        for (std::size_t to = 0; to < 6; ++to) {
            if (from == to || to / 2 > from / 2) {
                continue;
            }
            const double quality = item.loss(problem.precisions[from / 2]) -
                                   item.loss(problem.precisions[to / 2]);
            const double hit = from % 2 == to % 2 ? 0 :
                               (to % 2 ? -item.probability : item.probability);
            const auto gain = quality + static_cast<long double>(lambda) * hit;
            if (gain < 0 || (gain == 0 && quality == 0 && hit <= 0)) {
                continue;
            }
            const Bytes cost = required(from, to);
            heaps[from * 6 + to].push({cost == 0, cost ? gain / cost : gain, quality, hit, i});
        }
    };
    for (std::size_t i = 0; i < items.size(); ++i) {
        enqueue(i);
    }
    for (;;) {
        std::size_t best = heaps.size();
        for (std::size_t k = 0; k < heaps.size(); ++k) {
            auto& heap = heaps[k];
            while (!heap.empty() && code(plan.assignments[heap.top().item]) != k / 6) {
                heap.pop();
            }
            if (heap.empty() || required(k / 6, k % 6) > available[k % 2]) {
                continue;
            }
            if (best == heaps.size() || heaps[best].top() < heap.top()) {
                best = k;
            }
        }
        if (best == heaps.size()) {
            break;
        }
        const auto i = heaps[best].top().item;
        heaps[best].pop();
        const auto from = best / 6, to = best % 6;
        available[from % 2] += size(from);
        available[to % 2] -= size(to);
        plan.assignments[i] = decode(to);
        enqueue(i);
    }
    // Within a precision, swapping tiers preserves both byte totals and
    // distortion. Give the existing fast slots to the hottest experts.
    std::array<std::size_t, 3> slots{};
    for (const auto a : plan.assignments) {
        slots[detail::index(a.precision)] += a.tier == Tier::FastTier;
    }
    for (const auto i : order) {
        auto& a = plan.assignments[i];
        auto& remaining = slots[detail::index(a.precision)];
        a.tier = remaining ? Tier::FastTier : Tier::HostTier;
        if (remaining) {
            --remaining;
        }
    }
    evaluate(problem, plan);
    return plan;
}

std::vector<Point> pareto_frontier(const Problem& problem, std::span<const double> lambdas,
                                   Solver solver, Bytes quantum_bytes) {
    std::vector<double> weights(lambdas.begin(), lambdas.end());
    for (auto lambda : weights) {
        detail::check_lambda(lambda);
    }
    std::sort(weights.begin(), weights.end());
    weights.erase(std::unique(weights.begin(), weights.end()), weights.end());
    std::vector<Point> points;
    for (double lambda : weights) {
        Plan plan;
        switch (solver) {
        case Solver::Uniform: plan = solve_uniform(problem, lambda); break;
        case Solver::Greedy: plan = solve_greedy(problem, lambda); break;
        case Solver::Exact: plan = solve_exact(problem, lambda, quantum_bytes); break;
        default: throw std::invalid_argument("unknown solver");
        }
        points.push_back({lambda, evaluate(problem, plan), std::move(plan)});
    }
    std::sort(points.begin(), points.end(), [](const Point& a, const Point& b) {
        return std::tie(a.metrics.distortion, a.metrics.latency, a.lambda) <
               std::tie(b.metrics.distortion, b.metrics.latency, b.lambda);
    });
    std::vector<Point> frontier;
    for (auto& point : points) {
        if (frontier.empty() || point.metrics.latency < frontier.back().metrics.latency) {
            frontier.push_back(std::move(point));
        }
    }
    return frontier;
}

} // namespace moe
