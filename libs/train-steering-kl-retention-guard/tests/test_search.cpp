#include "support.hpp"

int main() {
    // The target token peaks at alpha=2 and loses to token 2 at large scales.
    const rg::ProbeSuite peaked({{"reasoning", 3, {0, 0, -4}, {0, 1, 2}, {{0, 1}}}});
    const rg::Bounds goal{20, 0, 0.2};
    const rg::SafeScaleFinder finder(goal);
    CHECK(peaked.evaluate(8).summary.target_shift < goal.min_target_shift);
    const auto result = finder.find(peaked, {8, 1e-9});
    CHECK(result.accepted() && result.applied_alpha > 2 && result.applied_alpha < 4);
    CHECK(result.candidate.alpha == result.applied_alpha);
    CHECK(result.upper_bound - result.applied_alpha <= 1e-9);
    CHECK(rg::check(result.candidate.summary, goal).accepted());
    CHECK(!rg::check(peaked.evaluate(result.upper_bound).summary, goal).accepted());

    const auto peak = peaked.evaluate(2, rg::Backend::scalar).summary.target_shift;
    const auto narrow = rg::SafeScaleFinder({20, 0, peak - 1e-10}).find(peaked, {7, 1e-10});
    CHECK(narrow.accepted() && narrow.applied_alpha >= 2 && narrow.applied_alpha < 2.001);
    const auto unreachable = rg::SafeScaleFinder({20, 0, peak + 0.01}).find(peaked, {8});
    CHECK(unreachable.status == rg::SearchStatus::infeasible && unreachable.applied_alpha == 0);
    close_to(unreachable.candidate.summary.target_shift, peak);

    const auto insufficient = finder.find(peaked, {8, 1e-10, 2});
    CHECK(insufficient.status == rg::SearchStatus::iteration_limit);
    CHECK(insufficient.applied_alpha == 0);
    const auto capped = finder.find(peaked, {1});
    CHECK(capped.accepted() && capped.applied_alpha == 1 && capped.iterations == 0);
    const auto no_change = finder.find(peaked, {0});
    CHECK(no_change.status == rg::SearchStatus::infeasible && no_change.applied_alpha == 0);
    const auto early = finder.find(peaked, {0.01});
    CHECK(early.status == rg::SearchStatus::infeasible);
}
