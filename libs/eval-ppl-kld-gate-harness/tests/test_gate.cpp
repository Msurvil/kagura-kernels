#include "check.hpp"
#include "ppl_gate/gate.hpp"

#include <array>

int main() {
    const std::array categories{"code", "math", "logic", "long-ctx"};
    ppl_gate::Suite suite;
    for (const auto* category : categories)
        for (int id = 0; id < 3; ++id) suite.prompts.push_back({category, std::to_string(id)});
    for (int id = 0; id < 9; ++id) suite.stages.push_back("step" + std::to_string(id));

    using ppl_gate::Metric;
    using ppl_gate::Verdict;
    ppl_gate::GateConfig config;
    config.rules = {{Metric::mean_kl, 0.04, 0.05}, {Metric::ppl_delta_pct, 1.0, 1.5},
                    {Metric::p95_kl, 0.1, 0.2}, {Metric::max_kl, 0.2, 0.3},
                    {Metric::mean_jsd, 0.1, 0.5}, {Metric::top1_flip_rate, 0, 0},
                    {Metric::top5_flip_rate, 0, 0}};
    ppl_gate::QuantRegressionGate gate(suite, config);
    const std::array<float, 2> ref{0, 0}, mid{0, -1}, high{0, -2};
    for (int id = 107; id >= 0; --id) {
        const auto& values = id == 107 ? high : id >= 102 ? mid : ref;
        gate.observe(id / 9, id % 9, ref, values, 1);
    }
    const auto report = gate.finish("q4");
    const auto& all = report.overall;
    test::require(all.count == 108);
    const double a = std::log(1 + std::exp(1.0));
    const double b = std::log(1 + std::exp(2.0));
    const double expected = (102 * std::log(2.0) + 5 * a + b) / 108;
    test::near(all.candidate_nll, expected);
    test::near(all.reference_ppl, 2);
    test::near(all.candidate_ppl, std::exp(expected));
    test::near(all.delta_ppl, std::exp(expected) - 2);
    test::near(all.ppl_delta_pct, 50 * (std::exp(expected) - 2));
    const double mid_kl = std::log(std::cosh(0.5));
    const double high_kl = std::log(std::cosh(1.0));
    test::near(all.full_kl.mean, (5 * mid_kl + high_kl) / 108);
    test::near(all.full_kl.p95, mid_kl);
    test::near(all.full_kl.maximum, high_kl);
    test::near(all.top64_kl.p95, mid_kl);
    test::require(report.categories.size() == 4 && report.stages.size() == 9);
    test::require(report.categories.back().name == "long-ctx");
    test::require(report.categories.back().summary.count == 27);
    test::near(report.categories.back().summary.full_kl.mean, 4 * all.full_kl.mean);
    test::near(report.categories.front().summary.full_kl.maximum, 0);
    test::require(report.stages.back().summary.count == 12);
    test::near(report.stages.back().summary.full_kl.mean, high_kl / 12);
    test::require(report.checks.size() == config.rules.size());
    test::require(report.checks[0].verdict == Verdict::pass);
    test::require(report.checks[1].verdict == Verdict::fail);
    test::require(report.checks[2].verdict == Verdict::warn);
    test::require(report.checks[3].verdict == Verdict::fail);
    test::require(report.checks[5].verdict == Verdict::pass);
    test::require(report.verdict == Verdict::fail);

    const ppl_gate::Suite singleton{{{"math", "add"}}, {"stage"}};
    const double exact = ppl_gate::evaluate(ref, mid, 1).full_kl;
    for (const auto verdict : {Verdict::pass, Verdict::warn, Verdict::fail}) {
        const double warning = verdict == Verdict::pass ? exact : exact / 2;
        const double failure = verdict == Verdict::fail ? exact / 2 : exact;
        config.rules = {{Metric::mean_kl, warning, failure}};
        ppl_gate::QuantRegressionGate single(singleton, config);
        single.observe(0, 0, ref, mid, 1);
        test::require(single.finish("threshold").verdict == verdict);
    }

    std::array<float, 65> tied{}, outside{};
    outside[64] = 10;
    config.rules = {{Metric::mean_kl, 0.04, 0.05}};
    config.kl_mode = ppl_gate::KlMode::top64;
    ppl_gate::QuantRegressionGate restricted(singleton, config);
    restricted.observe(0, 0, tied, outside, 0);
    const auto top = restricted.finish("restricted");
    test::require(top.overall.full_kl.mean > 1 && top.verdict == Verdict::pass);
    test::near(top.checks[0].observed, 0);
    test::near(top.ci95.mean_kl.upper, 0);
}
