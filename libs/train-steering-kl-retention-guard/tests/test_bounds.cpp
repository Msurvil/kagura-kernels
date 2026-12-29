#include "support.hpp"

int main() {
    const rg::ProbeSuite suite({{"code", 2, {1, 0, 5, 0}, {0, 1, 0, 1}, {{0, 1}, {0, 1}}},
                                {"reasoning", 2, {3, 0}, {0, 1}, {{0, 1}}},
                                {"math", 2, {2, 0}, {0, 1}, {{0, 1}}}});
    const auto at_tie = suite.evaluate(1, rg::Backend::scalar).summary;
    const rg::Bounds exact{at_tie.worst.kl, 1, at_tie.target_shift};
    CHECK(rg::check(at_tie, exact).accepted());
    auto tighter = exact;
    tighter.kl_cap = std::nextafter(exact.kl_cap, 0.0);
    CHECK(!rg::check(at_tie, tighter).retention_ok);
    const auto after = suite.evaluate(std::nextafter(1.0, 2.0)).summary;
    CHECK(after.worst.top1_preserve == 0.5);
    CHECK(!rg::check(after, {10, std::nextafter(0.5, 1.0), 0}).retention_ok);
    CHECK(rg::check(after, {10, 0.5, 0}).retention_ok);

    const auto by_kl = rg::SafeScaleFinder(exact).find(suite, {4, 1e-10});
    CHECK(by_kl.accepted() && by_kl.applied_alpha == 1);
    const auto by_top1 = rg::SafeScaleFinder({10, 0.5, 0.1}).find(suite, {4, 1e-9});
    CHECK(by_top1.accepted() && by_top1.applied_alpha == 2);
    CHECK(by_top1.candidate.summary.worst.top1_preserve == 0.5);
    const auto impossible = rg::SafeScaleFinder({10, 1, 2}).find(suite, {4});
    CHECK(!impossible.accepted() && impossible.applied_alpha == 0);
    const auto baseline = rg::SafeScaleFinder({0, 1, 0}).find(suite, {4, 1e-10});
    CHECK(baseline.accepted() && baseline.applied_alpha == 0);

    // At an exact tie the lower token id wins, even if it was not the baseline winner.
    const rg::ProbeSuite open({{"math", 2, {0, 1}, {1, 0}, {{1, 0}}}});
    const auto boundary = rg::SafeScaleFinder({5, 1, 0}).find(open, {2, 1e-12});
    CHECK(boundary.accepted() && boundary.applied_alpha < 1 && boundary.upper_bound == 1);
    CHECK(1 - boundary.applied_alpha <= 1e-12);
}
