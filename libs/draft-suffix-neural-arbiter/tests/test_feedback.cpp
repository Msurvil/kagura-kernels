#include "support.hpp"

int main() {
    dsna::ProposalArbiter arbiter;
    test::Draft draft;
    const dsna::Candidate strong[]{test::candidate(16, 6)};
    const dsna::Candidate prefix[]{test::candidate(16, 2)};
    const dsna::Token shadow[]{10, 11, 42, 0};
    auto p = arbiter.propose(strong, 6, 0.3, draft);
    arbiter.observe(p, {});
    CHECK(arbiter.telemetry().steps == 0);
    auto out = arbiter.observe(p, p.primary.view(), shadow, 50);
    CHECK(out.accepted == 6 && out.suffix_accepted == 6 && out.neural_accepted == 0);
    const auto& t = arbiter.telemetry();
    CHECK(t.neural_calls_avoided == 1 && t.neural_calls == 0);
    CHECK(t.counterfactual_suffix_accepted == 6 && t.counterfactual_neural_accepted == 2);
    CHECK(arbiter.rates(strong[0], 0.3).neural_trials == 0);
    CHECK(test::close(t.net_latency_saved_ns, 14450));

    p = arbiter.propose(prefix, 6, 0.85, draft);
    const dsna::Token correct[]{10, 11, 80, 81, 99};
    out = arbiter.observe(p, correct);
    CHECK(out.accepted == 4 && out.suffix_accepted == 2 && out.neural_accepted == 2);
    CHECK(t.hybrid_stitched_tokens == 4);
    CHECK(t.neural_calls == 1 && t.neural_observations == 1);
    CHECK(t.suffix_accepted == 8 && t.neural_accepted == 2);
    CHECK(test::close(t.net_latency_saved_ns, 18450));
    const dsna::Token wrong[]{10, 12, 80, 81};
    out = arbiter.observe(p, wrong);
    CHECK(out.accepted == 1 && out.suffix_accepted == 1);
    CHECK(arbiter.rates(prefix[0], 0.85).neural_trials == 1);
    CHECK(arbiter.rates(prefix[0], 0.85, 1).suffix_trials == 2);

    dsna::ProposalArbiter tree({10000, 0, 0, 10});
    const dsna::Candidate weak[]{test::candidate(2, 4)};
    p = tree.propose(weak, 4, 0.6, draft);
    CHECK(p.two_branches);
    out = tree.observe(p, p.alternate(), {}, 25);
    CHECK(out.chose_alternate && out.suffix_accepted == 4 && out.neural_accepted == 0);
    out = tree.observe(p, p.primary.view());
    CHECK(!out.chose_alternate && out.neural_accepted == 4 && out.suffix_accepted == 0);
    const dsna::Token miss[]{0};
    out = tree.observe(p, miss);
    CHECK(!out.chose_alternate && out.accepted == 0);
    const auto& stats = tree.telemetry();
    CHECK(stats.tree_steps == 3 && stats.alternate_wins == 1);
    CHECK(stats.counterfactual_neural_accepted == 4 && stats.counterfactual_suffix_accepted == 4);
    CHECK(stats.hybrid_stitched_tokens == 0);
    CHECK(test::close(stats.net_latency_saved_ns, -55));
}
