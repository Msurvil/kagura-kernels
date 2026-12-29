#include "moe/trace.hpp"
#include "support.hpp"

int main() {
    const TraceSampler trace(fixture(), example_plan());
    const auto observed = trace.sample(400000, 98765);
    const auto repeated = trace.sample(400000, 98765);
    CHECK(observed.fast_hit_rate == repeated.fast_hit_rate);
    CHECK(observed.distortion == repeated.distortion);
    near(observed.fast_hit_rate, trace.predicted().fast_hit_rate, 0.003);
    near(observed.distortion, trace.predicted().distortion, 0.003);
    throws<std::invalid_argument>([&] { trace.sample(0, 0); });

    auto p = fixture();
    p.layers = {{3, {0, 1, 0}}};
    Plan plan{{{P_high, FastTier}, {P_low, HostTier}, {P_high, FastTier}}};
    const auto cold = TraceSampler(p, plan).sample(1000, 0);
    near(cold.fast_hit_rate, 0);
    near(cold.distortion, 3);
    p.layers[0].frequencies = {1, 0, 8};
    const auto hot = TraceSampler(p, plan).sample(1, 42);
    near(hot.fast_hit_rate, 1);
    near(hot.distortion, 0);
    plan.assignments.pop_back();
    throws<std::invalid_argument>([&] { TraceSampler bad(p, plan); });
}
