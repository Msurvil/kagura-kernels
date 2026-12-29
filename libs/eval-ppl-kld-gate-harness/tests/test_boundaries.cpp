#include "check.hpp"
#include "ppl_gate/gate.hpp"

#include <array>
#include <limits>

int main() {
    using Invalid = std::invalid_argument;
    const std::array<float, 1> one{0};
    const std::array<float, 2> pair{0, 0};
    const auto single = ppl_gate::evaluate(one, one, 0);
    test::near(single.candidate_ppl, 1);
    test::near(single.top5_overlap, 1);
    test::require(!single.top1_flip && !single.top5_flip);
    test::throws<Invalid>([] { (void)ppl_gate::evaluate({}, {}, 0); });
    test::throws<Invalid>([&] { (void)ppl_gate::evaluate(one, pair, 0); });
    test::throws<Invalid>([&] { (void)ppl_gate::evaluate(one, one, 1); });
    test::throws<Invalid>([&] { (void)ppl_gate::evaluate(one, one, 0, static_cast<ppl_gate::Backend>(99)); });
    if (!ppl_gate::avx2_available()) {
        test::throws<std::runtime_error>([&] {
            (void)ppl_gate::evaluate(one, one, 0, ppl_gate::Backend::avx2);
        });
    }
    for (const float bad : {std::numeric_limits<float>::quiet_NaN(),
                            std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity()}) {
        std::array<float, 83> clean{}, block{};
        block[76] = bad;
        test::throws<Invalid>([&] { (void)ppl_gate::evaluate(block, clean, 0); });
        test::throws<Invalid>([&] { (void)ppl_gate::evaluate(clean, block, 0); });
        const std::array<float, 2> invalid{0, bad};
        test::throws<Invalid>([&] { (void)ppl_gate::evaluate(invalid, pair, 0); });
        test::throws<Invalid>([&] { (void)ppl_gate::evaluate(pair, invalid, 0); });
    }
    const std::array<float, 2> huge{0, 1000};
    test::throws<std::overflow_error>([&] { (void)ppl_gate::evaluate(pair, huge, 0); });

    using Gate = ppl_gate::QuantRegressionGate;
    test::throws<Invalid>([] { Gate gate({}); });
    test::throws<Invalid>([] { Gate gate({{{"", "p"}}, {"a"}}); });
    test::throws<Invalid>([] { Gate gate({{{"x", "p"}, {"x", "p"}}, {"a"}}); });
    test::throws<Invalid>([] { Gate gate({{{"x", "p"}}, {"a", "a"}}); });
    ppl_gate::Suite suite{{{"x", "p"}}, {"a"}};
    ppl_gate::GateConfig config;
    config.rules[0].warn_above = 1;
    test::throws<Invalid>([&] { Gate gate(suite, config); });
    config.rules[0].warn_above = std::numeric_limits<double>::quiet_NaN();
    test::throws<Invalid>([&] { Gate gate(suite, config); });
    config.rules.clear();
    test::throws<Invalid>([&] { Gate gate(suite, config); });
    config = {};
    config.bootstrap_replicates = 0;
    test::throws<Invalid>([&] { Gate gate(suite, config); });

    Gate gate(suite);
    test::throws<std::out_of_range>([&] { gate.observe(1, 0, one, one, 0); });
    test::throws<std::out_of_range>([&] { gate.observe(0, 1, one, one, 0); });
    test::throws<Invalid>([&] { gate.observe(0, 0, pair, one, 0); });
    test::throws<std::logic_error>([&] { (void)gate.finish("incomplete"); });
    gate.observe(0, 0, one, one, 0);
    test::throws<std::logic_error>([&] { gate.observe(0, 0, one, one, 0); });
    test::throws<Invalid>([&] { (void)gate.finish(""); });
    test::require(gate.finish("identity").verdict == ppl_gate::Verdict::pass);
}
