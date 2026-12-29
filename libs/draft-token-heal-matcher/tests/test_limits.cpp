#include "support.hpp"

#include <stdexcept>

int main() {
    const token_heal::Vocabulary vocab({"a", "b", "ab", "aaa"});
    token_heal::SpeculativeHealReconciler matcher(vocab, 3, 2);
    const test::Ids a{0};
    const test::Ids b{1};
    const test::Ids unknown{UINT32_MAX};
    test::Mask mask(1);
    test::expect_throw<std::out_of_range>([&] { matcher.write_step_mask(0, mask); });
    test::expect_throw<std::invalid_argument>([&] { (void)matcher.prepare({}, 1); });
    test::expect_throw<std::invalid_argument>([&] { (void)matcher.heal(a, b, 2); });
    test::expect_throw<std::invalid_argument>([&] { (void)matcher.heal(test::Ids{0, 1, 0}, b, 3); });
    test::expect_throw<std::out_of_range>([&] { (void)matcher.prepare(unknown, 1); });
    test::expect_throw<std::out_of_range>([&] { (void)matcher.heal(unknown, a, 0); });
    test::expect_throw<std::out_of_range>([&] { (void)matcher.reconcile(a, unknown, "b", 1); });
    test::expect_throw<std::out_of_range>([&] { (void)matcher.verify(a, b, unknown, 1); });
    test::expect_throw<std::length_error>([&] { (void)matcher.heal(test::Ids{3}, b, 1); });
    test::expect_throw<std::length_error>([&] { (void)matcher.reconcile({}, {}, "bbbb", 0); });
    test::expect_throw<std::length_error>([&] { (void)matcher.reconcile({}, {}, "bbb", 0); });
    test::expect_throw<std::length_error>([&] { (void)matcher.heal({}, test::Ids{0, 0, 0}, 0); });
    test::expect_throw<std::length_error>([&] { (void)matcher.verify(a, b, test::Ids{0, 1}, 0); });
    test::expect_throw<std::invalid_argument>([&] { vocab.write_prefix_mask("ab", {}); });

    const auto fit = matcher.reconcile(a, b, "bb", 1);
    test::check(fit && test::same(fit->reconciled_tokens, {2, 1}));
    test::expect_throw<std::invalid_argument>([&] { matcher.write_step_mask(0, {}); });
    test::expect_throw<std::out_of_range>([&] { matcher.write_step_mask(2, mask); });
    matcher.write_step_mask(1, mask);
    test::check(mask[0] == 2);
    test::check(!matcher.reconcile({}, {}, "c", 0));
    test::expect_throw<std::out_of_range>([&] { matcher.write_step_mask(0, mask); });
    test::check(matcher.heal(a, b, 1).has_value());
    (void)matcher.prepare(a, 0);
    test::expect_throw<std::out_of_range>([&] { matcher.write_step_mask(0, mask); });
}
