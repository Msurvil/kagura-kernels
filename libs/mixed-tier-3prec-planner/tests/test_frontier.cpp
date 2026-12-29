#include "support.hpp"

#include <algorithm>
#include <limits>

int main() {
    const auto problem = fixture();
    constexpr std::array weights{100., 1., 0., 0.5, 1., 0., 0.1, 0.2, 0.75};
    for (auto solver : {Solver::Uniform, Solver::Greedy, Solver::Exact}) {
        const auto points = pareto_frontier(problem, weights, solver, 2);
        CHECK(!points.empty());
        if (solver == Solver::Exact) {
            CHECK(points.size() >= 2);
        }
        for (std::size_t i = 0; i < points.size(); ++i) {
            const auto& point = points[i];
            check_budgets(problem, point.plan);
            const auto metrics = evaluate(problem, point.plan);
            near(metrics.distortion, point.metrics.distortion);
            near(metrics.latency, point.metrics.latency);
            CHECK(std::find(weights.begin(), weights.end(), point.lambda) != weights.end());
            if (i > 0) {
                CHECK(points[i-1].metrics.distortion < metrics.distortion);
                CHECK(points[i-1].metrics.latency > metrics.latency);
            }
            if (solver == Solver::Exact) {
                for (const auto& other : points) {
                    CHECK(metrics.objective(point.lambda) <= other.metrics.objective(point.lambda) + 1e-12);
                }
            }
        }
        auto reversed = weights;
        std::reverse(reversed.begin(), reversed.end());
        const auto again = pareto_frontier(problem, reversed, solver, 2);
        CHECK(points.size() == again.size());
        for (std::size_t i = 0; i < points.size(); ++i) {
            CHECK(points[i].plan == again[i].plan);
            CHECK(points[i].lambda == again[i].lambda);
        }
    }
    CHECK(pareto_frontier(problem, {}).empty());
    const std::array invalid{0., std::numeric_limits<double>::quiet_NaN()};
    throws<std::invalid_argument>([&] { pareto_frontier(problem, invalid); });
    throws<std::invalid_argument>([&] { pareto_frontier(problem, weights, Solver::Exact, 0); });
    auto impossible = problem;
    impossible.fast_budget = 11;
    throws<std::domain_error>([&] { pareto_frontier(impossible, weights); });
}
