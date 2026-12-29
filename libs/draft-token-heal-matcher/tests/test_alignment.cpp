#include "support.hpp"

namespace test {
void location(const token_heal::Reconciliation& result, std::size_t step, std::size_t offset,
              std::size_t token, std::size_t intra,
              std::source_location loc = std::source_location::current()) {
    const auto& point = result.draft_boundaries[step];
    test::check(point.byte_offset == offset && point.token_index == token &&
                point.intra_token == intra, loc);
}
} // namespace test

int main() {
    using token_heal::DraftBoundary;
    const token_heal::Vocabulary vocab({"P", "he", "llo", " ", "wo", "rld", "hello",
                                        " world", "ll", "o", " w", "orld", "hello w",
                                        "x", "rX", "he", "lo"});
    token_heal::SpeculativeHealReconciler matcher(vocab, 64, 16);
    const test::Ids prompt{0, 1};
    const test::Ids draft{2, 3, 4, 5};
    const auto merge = matcher.verify(prompt, draft, test::Ids{12, 11}, 1);
    test::check(merge && merge->exact_match && merge->matched_draft_tokens == 4);
    test::check(merge->matched_bytes == 9 && merge->rollback_token == 1);
    test::check(merge->token_offsets.size() == 4 && merge->token_offsets[2] == 8);
    test::check(merge->draft_boundaries.size() == 5);
    test::location(*merge, 0, 3, 1, 2);
    test::location(*merge, 1, 6, 1, 5);
    test::location(*merge, 2, 7, 1, 6);
    test::location(*merge, 3, 9, 2, 1);
    test::location(*merge, 4, 12, 3, 0);

    const auto split = matcher.verify(test::Ids{0, 6}, test::Ids{7}, test::Ids{6, 3, 4, 5}, 1);
    test::check(split && split->exact_match && split->matched_bytes == 6);
    test::check(split->rollback_token == 2 && split->rollback_byte() == 6);
    test::location(*split, 0, 6, 2, 0);
    test::location(*split, 1, 12, 5, 0);

    const auto late = matcher.verify(prompt, draft, test::Ids{1, 2, 3, 4, 14}, 1);
    test::check(late && !late->exact_match && late->matched_bytes == 7);
    test::check(late->matched_draft_tokens == 3 && late->rollback_token == 5);
    test::check(late->rollback_byte() == 9);
    test::location(*late, 3, 9, 5, 0);
    test::location(*late, 4, 12, DraftBoundary::unmatched, 0);

    const auto shorter = matcher.reconcile(prompt, draft, "llo w", 1);
    test::check(shorter && !shorter->exact_match && shorter->matched_draft_tokens == 2);
    test::check(shorter->matched_bytes == 5);
    test::location(*shorter, 3, 9, DraftBoundary::unmatched, 0);
    const auto longer = matcher.verify(prompt, draft, test::Ids{1, 2, 3, 4, 5, 13}, 1);
    test::check(longer && !longer->exact_match && longer->matched_draft_tokens == 4);
    test::check(longer->matched_bytes == 9 && longer->rollback_token == 6);
    test::location(*longer, 4, 12, 6, 0);

    const auto duplicate = matcher.verify(prompt, draft, test::Ids{15, 2, 3, 4, 5}, 1);
    test::check(duplicate && duplicate->exact_match && duplicate->rollback_token == 1);
    const auto differ = matcher.reconcile(prompt, draft, "xlo world", 1);
    test::check(differ && !differ->exact_match && differ->matched_bytes == 0);
    test::check(differ->matched_draft_tokens == 0);
    test::location(*differ, 4, 12, DraftBoundary::unmatched, 0);

    // Feed the last result straight into the next call, including a rewound ID.
    const auto prior = matcher.heal({}, prompt, 0);
    test::check(prior && test::same(prior->reconciled_tokens, prompt));
    const auto continued = matcher.heal(prior->reconciled_tokens, draft, 1);
    test::check(continued && continued->exact_match && continued->rollback_token == 1);
    const auto split_again = matcher.verify({}, continued->reconciled_tokens,
                                             test::Ids{0, 1, 2, 3, 4, 5}, 0);
    test::check(split_again && split_again->exact_match && split_again->rollback_token == 1);
}
