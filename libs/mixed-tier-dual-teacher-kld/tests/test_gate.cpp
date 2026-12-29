#include "check.hpp"

#include <array>

using namespace mixed_kld;

namespace {

GateConfig disabled() {
    GateConfig config;
    config.fp_kl = config.mid_kl = config.retention_gap = {};
    config.fp_flip_rate = config.mid_flip_rate = {};
    return config;
}

} // namespace

int main() {
    const std::array<float, 4> fp{2, 1, 0, -1}, mid{2, 0, 0, -1}, c{1, 2, -1, 0};
    const auto example = Evaluator(4).evaluate(fp, mid, c, 0);
    CHECK(example.retention_gap > 0);

    // Isolate each of the three upper limits, including strict boundary behavior.
    for (auto member : {&GateConfig::fp_kl, &GateConfig::mid_kl, &GateConfig::retention_gap}) {
        const double value = member == &GateConfig::fp_kl ? example.fp.forward_kl
                           : member == &GateConfig::mid_kl ? example.mid.forward_kl
                                                           : example.retention_gap;
        for (auto verdict : {Verdict::pass, Verdict::warn, Verdict::fail}) {
            auto config = disabled();
            (config.*member).maximum = {verdict == Verdict::pass ? value : value / 2,
                                        verdict == Verdict::fail ? value * 0.75 : value};
            DualTeacherGate gate(4, 1, config);
            CHECK(gate.observe(0, fp, mid, c, 0).verdict == verdict);
            CHECK(gate.summary()->verdict == verdict);
        }
    }

    auto config = disabled();
    config.fp_kl.p95 = {0.01, 0.03};
    DualTeacherGate gate(4, 2, config);
    CHECK(!gate.summary() && !gate.stage_summary(1));
    for (int i = 0; i < 19; ++i) gate.observe(0, fp, mid, fp, 1);
    CHECK(gate.observe(1, fp, mid, c, 1).verdict == Verdict::pass);
    const auto first = gate.stage_summary(0).value();
    CHECK(first.retention_gap.maximum < 0);
    CHECK(first.verdict == Verdict::pass && gate.stage_summary(1)->verdict == Verdict::fail);
    const auto pooled = gate.summary().value();
    CHECK(pooled.count == 20 && pooled.fp.forward_kl.p95 == 0);
    NEAR(pooled.fp.forward_kl.mean, example.fp.forward_kl / 20, 1e-15);
    CHECK(pooled.verdict == Verdict::pass);
    gate.observe(1, fp, mid, c, 1);
    CHECK(gate.summary()->verdict == Verdict::fail);

    config = disabled();
    config.retention_gap.mean = {-1, 0};
    DualTeacherGate mean(4, 1, config);
    CHECK(mean.observe(0, fp, mid, mid, 2).verdict == Verdict::pass);
    CHECK(mean.summary()->verdict == Verdict::warn);
    mean.observe(0, fp, mid, c, 2);
    CHECK(mean.summary()->verdict == Verdict::fail);

    for (auto member : {&GateConfig::fp_flip_rate, &GateConfig::mid_flip_rate}) {
        config = disabled();
        config.*member = {0.25, 0.50};
        DualTeacherGate flips(4, 1, config);
        flips.observe(0, fp, c, member == &GateConfig::fp_flip_rate ? fp : c, 0);
        CHECK(flips.summary()->verdict == Verdict::pass);
        flips.observe(0, fp, c, member == &GateConfig::fp_flip_rate ? c : fp, 0);
        CHECK(flips.summary()->verdict == Verdict::warn);
        flips.observe(0, fp, c, member == &GateConfig::fp_flip_rate ? c : fp, 0);
        CHECK(flips.summary()->verdict == Verdict::fail);
    }
}
