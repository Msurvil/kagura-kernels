#include "support.hpp"

int main() {
    using token_heal::mask_contains;
    const token_heal::Vocabulary vocab({"p", "a", "b", "c", "ab", "abc", "abcd", "d", ""});
    token_heal::SpeculativeHealReconciler matcher(vocab, 32, 16);
    const test::Ids prompt{0, 1, 2};
    const test::Ids draft{3, 7};
    const auto two = matcher.prepare(prompt, 2);
    test::check(two.kept_prompt_tokens == 1 && two.prefix_bytes == "ab");
    test::check(two.mask.size() == 1 && two.mask[0] == 0x70);
    const auto merged = matcher.heal(prompt, draft, 2);
    test::check(merged && merged->exact_match);
    test::check(test::same(merged->reconciled_tokens, {0, 6}));
    test::check(merged->rollback_token == 1 && merged->rollback_byte() == 1);

    const auto one = matcher.prepare(prompt, 1);
    test::check(one.kept_prompt_tokens == 2 && one.prefix_bytes == "b");
    test::check(one.mask[0] == 4);
    const auto same = matcher.heal(prompt, draft, 1);
    test::check(same && same->exact_match && same->rollback_token == 5);
    test::check(test::same(same->reconciled_tokens, {0, 1, 2, 3, 7}));
    const auto no_rewind = matcher.prepare(prompt, 0);
    test::check(no_rewind.prefix_bytes.empty() && mask_contains(no_rewind.mask, 8));
    test::check(no_rewind.mask[0] == 0x1ff);
    const auto exact = matcher.heal(prompt, {}, 2);
    test::check(exact && exact->exact_match && test::same(exact->reconciled_tokens, {0, 4}));

    const test::Ids impossible{0, 1};
    test::check(matcher.prepare(impossible, 2).mask[0] == 0);
    test::check(!matcher.heal(impossible, draft, 2));
    test::check(!matcher.reconcile(prompt, draft, "z", 1));
    test::check(!matcher.verify(prompt, draft, test::Ids{1, 2, 3, 7}, 2));
    test::check(!matcher.verify(prompt, draft, {}, 1));
    test::check(!matcher.verify(prompt, draft, test::Ids{6}, 1));

    // Taking "ab" first would strand "c". Only the shorter "a" can reach the end.
    const token_heal::Vocabulary sparse({"a", "ab", "bc"});
    token_heal::SpeculativeHealReconciler fallback(sparse, 3, 2);
    const auto path = fallback.reconcile(test::Ids{0}, test::Ids{2}, "bc", 1);
    test::check(path && test::same(path->reconciled_tokens, {0, 2}));
    test::check(path->rollback_token == 2);
}
