#include "check.hpp"
#include "ppl_gate/report.hpp"

#include <array>

int main() {
    const ppl_gate::Suite suite{{{"math", "one"}, {"code", "two"}, {"math", "three"}}, {"a", "b"}};
    const std::array<float, 6> ref{1, 0, 0, 0, 0, -1}, flip{-1, 0, 0, 0, 0, 1};
    ppl_gate::GateConfig config;
    config.bootstrap_replicates = 2000;
    config.seed = 8712;
    const auto altered = ppl_gate::evaluate(ref, flip, 0);
    for (bool variable : {false, true}) {
        ppl_gate::QuantRegressionGate gate(suite, config);
        for (std::size_t i = 0; i < 3; ++i) {
            for (std::size_t stage = 0; stage < 2; ++stage) {
                // Code always flips twice. Each math prompt flips once in the fixed case.
                // In the variable case one math prompt flips twice and the other never flips.
                const bool change = i == 1 || (variable ? i == 0 : stage == i / 2);
                gate.observe(i, stage, ref, change ? flip : ref, 0);
            }
        }
        const auto report = gate.finish("cluster");
        test::require(ppl_gate::to_json(report) == ppl_gate::to_json(gate.finish("cluster")));
        const auto& ci = report.ci95;
        const double lo = variable ? 1.0 / 3 : 2.0 / 3;
        const double hi = variable ? 1.0 : 2.0 / 3;
        test::near(report.overall.top1_flip_rate, 2.0 / 3);
        test::near(ci.top1_flip_rate.lower, lo);
        test::near(ci.top1_flip_rate.upper, hi);
        test::near(ci.top5_flip_rate.lower, lo);
        test::near(ci.top5_flip_rate.upper, hi);
        test::near(ci.mean_kl.lower, lo * altered.full_kl);
        test::near(ci.mean_kl.upper, hi * altered.full_kl);
        test::near(ci.mean_jsd.lower, lo * altered.jsd);
        test::near(ci.mean_jsd.upper, hi * altered.jsd);
        test::near(ci.ppl_delta_pct.lower, 100 * std::expm1(2 * lo), 1e-10);
        test::near(ci.ppl_delta_pct.upper, 100 * std::expm1(2 * hi), 1e-10);
    }
}
