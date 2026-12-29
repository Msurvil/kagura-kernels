#include "support.hpp"

#include <limits>

int main() {
    auto p = fixture();
    const auto plan = example_plan();
    const auto m = evaluate(p, plan);
    CHECK(m.fast_tier_bytes == 18 && m.reserve_bytes == 12 && m.host_tier_bytes == 10);
    near(m.fast_hit_rate, 0.375);
    near(m.latency, 0.625);
    near(m.distortion, 0.3125);
    near(m.objective(0.1), 0.375);
    p.layers[1].frequencies = {10, 10, 20};
    near(evaluate(p, plan).distortion, m.distortion);
    p.layers[0].frequencies = {1, 0};
    near(evaluate(p, plan).distortion, 0.25);
    p.layers[0].sensitivity = 0;
    near(evaluate(p, plan).distortion, 0.25);

    auto invalid = [](Problem bad) {
        throws<std::invalid_argument>([&] { solve_greedy(bad); });
        throws<std::invalid_argument>([&] { solve_exact(bad); });
        throws<std::invalid_argument>([&] { solve_uniform(bad); });
    };
    for (double bad : {-1., std::numeric_limits<double>::infinity(),
                       std::numeric_limits<double>::quiet_NaN()}) {
        p = fixture();
        p.layers[1].frequencies[1] = bad;
        invalid(p);
        p = fixture();
        p.layers[0].sensitivity = bad;
        invalid(p);
        p = fixture();
        p.precisions[2].distortion = bad;
        invalid(p);
        throws<std::invalid_argument>([&] { m.objective(bad); });
        throws<std::invalid_argument>([&] { solve_exact(fixture(), bad); });
    }
    p = fixture();
    p.layers.clear();
    invalid(p);
    p = fixture();
    p.layers[0].frequencies = {};
    invalid(p);
    p.layers[0].frequencies = {0, 0};
    invalid(p);
    p = fixture();
    p.precisions[1].bytes = 7;
    invalid(p);
    p = fixture();
    p.precisions[2].bytes = 0;
    invalid(p);
    p = fixture();
    p.precisions[1].distortion = 1.1;
    invalid(p);
}
