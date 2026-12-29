#include "support.hpp"

int main() {
    dsna::ProposalArbiter arbiter;
    test::Draft draft;
    const dsna::Candidate strong[]{test::candidate(16, 8)};
    const dsna::Candidate short_span[]{test::candidate(16, 2)};
    const dsna::Candidate weak[]{test::candidate(2, 6)};
    auto p = arbiter.propose(strong, 0, 0.5, draft);
    CHECK(p.primary.size == 0 && draft.calls == 0);
    p = arbiter.propose(strong, 6, 0.7, draft);
    CHECK(p.mode == dsna::Mode::SuffixOnly && p.suffix_prefix == 6);
    CHECK(draft.calls == 0 && p.draft_requested == 0);
    CHECK(test::equal(p.primary.view(), {10, 11, 12, 13, 14, 15}));
    CHECK(p.alternate().empty());

    p = arbiter.propose(weak, 6, 0.99, draft);
    CHECK(p.mode == dsna::Mode::NeuralOnly && draft.calls == 1);
    CHECK(draft.prefix.size == 0 && draft.requested == 6);
    CHECK(test::equal(p.primary.view(), {80, 81, 82, 83, 84, 85}));

    p = arbiter.propose(short_span, 6, 0.85, draft);
    CHECK(p.mode == dsna::Mode::HybridStitch && !p.two_branches);
    CHECK(p.suffix_prefix == 2 && draft.calls == 2 && draft.requested == 4);
    CHECK(test::equal(draft.prefix.view(), {10, 11}));
    CHECK(test::equal(p.primary.view(), {10, 11, 80, 81, 82, 83}));

    dsna::ProposalArbiter cheap_tree({10000, 0, 0, 1});
    p = cheap_tree.propose(weak, 4, 0.6, draft);
    CHECK(p.mode == dsna::Mode::HybridStitch && p.two_branches);
    CHECK(test::equal(p.primary.view(), {80, 81, 82, 83}));
    CHECK(test::equal(p.alternate(), {10, 11, 12, 13}));
    draft.first = 10;
    p = cheap_tree.propose(weak, 4, 0.6, draft);
    CHECK(p.mode == dsna::Mode::NeuralOnly && !p.two_branches);

    draft.limit = 1;
    draft.first = 9;
    p = cheap_tree.propose(weak, 4, 0.6, draft);
    CHECK(p.two_branches && p.primary.size == 1 && p.alternate().size() == 4);
    const double suffix_score = 0.61 + 0.61 * 0.61 + 0.61 * 0.61 * 0.61 + 0.61 * 0.61 * 0.61 * 0.61;
    CHECK(test::close(p.expected_accepted, suffix_score + 0.39 * 0.6));
    draft.first = 10;
    p = cheap_tree.propose(weak, 4, 0.6, draft);
    CHECK(p.mode == dsna::Mode::SuffixOnly && p.primary.size == 4);
    CHECK(test::equal(p.root_draft(), {10}));
    cheap_tree.observe(p, p.primary.view());
    CHECK(cheap_tree.telemetry().counterfactual_neural_accepted == 1);
    CHECK(cheap_tree.telemetry().neural_calls == 1);
    CHECK(cheap_tree.rates(weak[0], 0.6).neural_trials == 1);
    CHECK(cheap_tree.rates(weak[0], 0.6, 1).neural_trials == 0);
    p = arbiter.propose(short_span, 6, 0.85, draft);
    CHECK(p.primary.size == 3);
    CHECK(p.root_draft().empty());
    CHECK(test::close(p.expected_accepted, 0.96 + 0.96 * 0.96 * (1.0 + 0.85)));
    draft.limit = 0;
    p = arbiter.propose(weak, 6, 0.99, draft);
    CHECK(p.mode == dsna::Mode::SuffixOnly && p.draft_requested == 6);
    CHECK(p.primary.size == 6);
    draft.limit = 1000;
    const dsna::Candidate invalid[]{test::candidate(1, 5), test::candidate(65, 40), {}};
    p = arbiter.propose(invalid, 1000, 0.99, draft);
    CHECK(p.mode == dsna::Mode::NeuralOnly && p.primary.size == dsna::max_draft);
    CHECK(draft.requested == dsna::max_draft);
}
