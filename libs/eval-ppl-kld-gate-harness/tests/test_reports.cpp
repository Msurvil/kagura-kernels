#include "check.hpp"
#include "ppl_gate/report.hpp"

#include <array>
#include <limits>

namespace test {

ppl_gate::Report make_report(const std::string& name, float change) {
    const ppl_gate::Suite suite{{{"code", "escape \"quotes\""}, {"math", "a\\b"}}, {"a", "b"}};
    ppl_gate::GateConfig config;
    config.seed = std::numeric_limits<std::uint64_t>::max();
    ppl_gate::QuantRegressionGate gate(suite, config);
    for (std::size_t i = 0; i < 2; ++i) {
        for (std::size_t j = 0; j < 2; ++j) {
            std::array<float, 3> a{0, 0, 0}, b{0, 0, change};
            gate.observe(i, j, a, b, i + j);
        }
    }
    return gate.finish(name);
}

std::string replace(std::string text, const std::string& old_value, const std::string& new_value) {
    const auto pos = text.find(old_value);
    test::require(pos != std::string::npos);
    return text.replace(pos, old_value.size(), new_value);
}

}  // namespace test

int main() {
    const auto baseline = test::make_report("Q8|base\nline", 0);
    const auto other = test::make_report("Q4<value>", 1);
    const auto third = test::make_report("Q6", 0.01f);
    const std::filesystem::path path("test-baseline.json");
    ppl_gate::save_json(baseline, path);
    const auto loaded = ppl_gate::load_json(path);
    test::require(std::filesystem::remove(path));
    test::throws<std::ios_base::failure>([&] { (void)ppl_gate::load_json(path); });
    test::require(ppl_gate::to_json(baseline) == ppl_gate::to_json(loaded));
    const auto json = ppl_gate::to_json(other);
    test::require(ppl_gate::to_json(ppl_gate::from_json(" \n" + json + "\t")) == json);
    auto unicode = test::replace(json, "Q4<value>", "\\u03b1\\ud83d\\ude80");
    test::require(ppl_gate::from_json(unicode).candidate == "\xce\xb1\xf0\x9f\x9a\x80");
    const auto reordered = test::replace(json, "\"schema\":\"ppl_gate.v1\",\"candidate\":\"Q4<value>\"",
                                               "\"candidate\":\"Q4<value>\", \"schema\" : \"ppl_gate.v1\"");
    test::require(ppl_gate::to_json(ppl_gate::from_json(reordered)) == json);
    const std::array reports{loaded, other, third};
    const auto table = ppl_gate::comparison_markdown(reports);
    test::require(table.find("| Q8\\|base line | Q4&lt;value&gt; | Q6 |") != std::string::npos);
    test::require(table.find("| Verdict | PASS | FAIL | PASS |") != std::string::npos);
    test::require(table.find("Top-64 KL p95") != std::string::npos);
    test::require(table.find("Full KL max") != std::string::npos);
    test::require(table.find("95% CI") != std::string::npos);
    auto mixed = reports;
    mixed[1].suite.prompts[0].name = "different";
    test::throws<std::invalid_argument>([&] { (void)ppl_gate::comparison_markdown(mixed); });
    mixed = reports;
    mixed[1].tokens[0].target = 2;
    test::throws<std::invalid_argument>([&] { (void)ppl_gate::comparison_markdown(mixed); });
    test::throws<std::invalid_argument>([] { (void)ppl_gate::comparison_markdown({}); });
    for (const auto& invalid : {std::string("{}"), json.substr(1), json + "x",
             test::replace(json, "ppl_gate.v1", "ppl_gate.v2"),
             test::replace(json, "\"count\":4", "\"count\":3"),
             test::replace(json, "\"count\":4", "\"count\":04"),
             test::replace(json, "\"count\":4", "\"count\":4,\"count\":4"),
             test::replace(json, "\"mean_jsd\"", "\"unknown\""),
             test::replace(json, "Q4<value>", "\\ud800"),
             test::replace(json, "Q4<value>", "\xff"),
             test::replace(json, "\"FAIL\"", "\"PASS\""),
             test::replace(json, "\"seed\":", "\"seed\":-"),
             test::replace(json, "\"reference_nll\":", "\"reference_nll\":1e999")}) {
        test::throws<std::invalid_argument>([&] { (void)ppl_gate::from_json(invalid); });
    }
}
