#include "support.hpp"

int main() {
    const rg::ProbeSuite suite({{"code", 2, {0, 0, 0, 0}, {0, 1, 0, 1}, {{0, 1}, {1, 1}}},
                                {"math", 2, {0, 0}, {2, 0}, {{1, 1}}},
                                {"reasoning", 1, {7}, {2}, {{0, 0}}}});
    CHECK(suite.domain_count() == 3 && suite.sample_count(0) == 2);
    const std::array<double, 4> scales{0, std::log(3.0), 2, std::log(3.0)};
    const auto sweep = suite.sweep(scales);
    CHECK(sweep.size() == scales.size() && sweep[2].alpha == 2);
    const auto& e = sweep[1];
    CHECK(e.domains[0].samples == 2 && e.domains[1].name == "math");
    const auto& code = e.domains[0].metrics;
    const auto& math = e.domains[1].metrics;
    const auto& worst = e.summary.worst;
    close_to(code.perplexity_ratio, std::sqrt(4.0 / 3));
    close_to(math.perplexity_ratio, 5);
    close_to(math.target_shift, -std::log(5.0));
    close_to(e.summary.target_shift, (2 * std::log(1.5) - std::log(5.0)) / 4);
    CHECK(worst.kl == math.kl && worst.jsd == math.jsd);
    CHECK(worst.perplexity_ratio == math.perplexity_ratio && worst.target_shift == math.target_shift);
    CHECK(worst.top1_preserve == code.top1_preserve && worst.top1_preserve == 0);
    CHECK(worst.top5_overlap == 1 && worst.kl == sweep[3].summary.worst.kl);
    std::array<rg::Metrics, 3> out{};
    const auto summary = suite.evaluate_into(e.alpha, out);
    CHECK(summary.target_shift == e.summary.target_shift && out[1].kl == math.kl);
    const auto decision = rg::check(summary, {0.3, 0, -1});
    CHECK(decision.target_ok && !decision.retention_ok && !decision.accepted());
}
