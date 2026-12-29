#include "check.hpp"

#include <array>
#include <limits>
#include <numbers>

using namespace mixed_kld;

void run(Backend backend) {
    Evaluator evaluator(16, backend);
    const std::array<float, 1> single{-100};
    const auto one = evaluator.evaluate(single, single, single, 0);
    CHECK(one.fp.top1_agreement && one.mid.top5_overlap == 1);
    CHECK(one.fp.jsd == 0 && one.candidate_nll == 0);

    const std::array<float, 8> tied{};
    const std::array<float, 8> first{1, 0, 0, 0, 0, 0, 0, 0};
    const std::array<float, 8> cutoff{0, 1, 1, 1, 0, 1, 0, 1};
    const auto ties = evaluator.evaluate(tied, first, cutoff, 1);
    CHECK(!ties.fp.top1_agreement && ties.fp.top5_overlap == 0.6);
    CHECK(evaluator.evaluate(first, cutoff, tied, 4).fp.top1_agreement);
    const std::array<float, 2> up{1, 2}, down{2, 1};
    CHECK(evaluator.evaluate(up, up, down, 0).fp.top5_overlap == 1);

    const std::array<float, 8> a{100, -100, -100, -100, -100, -100, -100, -100};
    const std::array<float, 8> b{-100, 100, -100, -100, -100, -100, -100, -100};
    const auto extreme = evaluator.evaluate(a, tied, b, 0);
    NEAR(extreme.fp.forward_kl, 200, 1e-13);
    NEAR(extreme.fp.reverse_kl, 200, 1e-13);
    NEAR(extreme.fp.jsd, std::numbers::ln2, 1e-14);
    CHECK(extreme.fp.perplexity_delta == std::exp(200.0));
    CHECK(extreme.mid.jsd > 0 && extreme.mid.jsd < std::numbers::ln2);

    // Exercise the subnormal and zero-probability lanes with a well-supported target.
    const std::array<float, 5> far{0, -718, -2000, -740, -1000};
    const std::array<float, 5> flat{};
    const auto distant = evaluator.evaluate(far, far, flat, 0);
    CHECK(distant.fp.reverse_kl > 800 && std::isfinite(distant.fp.jsd));
    CHECK(evaluator.evaluate(far, far, far, 0).fp.jsd == 0);
    THROWS(std::overflow_error, evaluator.evaluate(far, far, flat, 2));
    const float high = std::numeric_limits<float>::max();
    const std::array<float, 4> huge{high, high, -high, high};
    std::array<double, 4> logs{};
    log_softmax(huge, logs, backend);
    NEAR(logs[0], -std::log(3.0), 1e-15);
    CHECK(std::isfinite(logs[2]) && logs[2] < -static_cast<double>(high));

    GateConfig config;
    config.backend = backend;
    DualTeacherGate gate(8, 2, config);
    gate.observe(1, first, tied, cutoff, 2);
    const float inf = std::numeric_limits<float>::infinity();
    for (float invalid : {inf, -inf, std::numeric_limits<float>::quiet_NaN()}) {
        for (std::size_t index = 0; index < tied.size(); ++index) {
            auto bad = tied;
            bad[index] = invalid;
            THROWS(std::invalid_argument, gate.observe(0, bad, tied, first, 1));
            THROWS(std::invalid_argument, gate.observe(1, tied, bad, first, 1));
            THROWS(std::invalid_argument, gate.observe(0, tied, first, bad, 1));
            std::array<double, 8> output{};
            THROWS(std::invalid_argument, log_softmax(bad, output, backend));
            for (double x : output) CHECK(x == 0);
        }
    }
    CHECK(!gate.stage_summary(0) && gate.stage_summary(1)->count == 1);
    CHECK(gate.summary()->count == 1);
}

int main() { test::backends(run); }
