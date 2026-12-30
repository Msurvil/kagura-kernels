#include "support.hpp"

#include <algorithm>
#include <cstdint>

namespace tp = traj_packer;

int main() {
    using enum tp::Outcome;
    using enum tp::Reason;
    const tp::Scorer scorer;
    checks::Record record(32);
    const auto clean = scorer.evaluate(record.view());
    CHECK(clean.accepted());
    CHECK(clean.quality_bp() == 10000);
    CHECK(clean.structure_bp == 10000 && clean.length_bp == 10000);
    CHECK(clean.verification_bp == 10000 && clean.repetition_bp == 0);

    record.outcomes = {passed, failed, skipped, passed, passed, passed};
    const auto threshold = scorer.evaluate(record.view());
    CHECK(threshold.accepted() && threshold.verification_bp == 8000);
    CHECK(threshold.quality_bp() == 9500);
    record.outcomes = {failed, passed, passed};
    const auto weak = scorer.evaluate(record.view());
    CHECK(weak.verification_bp == 6666 && weak.reasons == low_pass_rate);
    record.outcomes = {skipped};
    CHECK(scorer.evaluate(record.view()).reasons == no_tests);
    record.outcomes = {passed, static_cast<tp::Outcome>(255)};
    CHECK(scorer.evaluate(record.view()).reasons == bad_outcome);

    // Six assistant four-grams, two duplicates. The true ratio exceeds 3333 bp.
    checks::Record cycle(10);
    cycle.tokens = {99, 1, 2, 3, 4, 1, 2, 3, 4, 1};
    tp::Policy policy;
    policy.min_tokens = 2;
    policy.max_repeat_bp = 3333;
    const auto repeated = tp::Scorer(policy).evaluate(cycle.view());
    CHECK(repeated.repetition_bp == 3333 && repeated.reasons == repetition);
    policy.max_repeat_bp = 3334;
    CHECK(tp::Scorer(policy).evaluate(cycle.view()).accepted());
    cycle.turns = {{tp::Role::user, 0, 1}, {tp::Role::assistant, 1, 5},
                   {tp::Role::user, 5, 6}, {tp::Role::assistant, 6, 10}};
    cycle.blocks = {{1, 5}, {6, 10}};
    cycle.tokens = {99, 1, 2, 3, 4, 88, 1, 2, 3, 4};
    CHECK(tp::Scorer(policy).evaluate(cycle.view()).repetition_bp == 5000);
    policy.max_repeat_bp = 5000;
    CHECK(tp::Scorer(policy).evaluate(cycle.view()).accepted());

    checks::Record prompt(40);
    std::fill(prompt.tokens.begin(), prompt.tokens.end(), 7u);
    prompt.turns = {{tp::Role::user, 0, 37}, {tp::Role::assistant, 37, 40}};
    prompt.blocks = {{37, 40}};
    CHECK(scorer.evaluate(prompt.view()).repetition_bp == 0);

    checks::Record multi(14);
    std::fill(multi.tokens.begin(), multi.tokens.end(), 8u);
    multi.blocks.clear();
    multi.outcomes = {failed};
    const auto reasons = scorer.evaluate(multi.view()).reasons;
    CHECK(reasons == (too_short | missing_code | repetition | low_pass_rate));
    CHECK(tp::has_reason(reasons, repetition));
    CHECK(!tp::has_reason(reasons, bad_turns));
    return 0;
}
