#include "support.hpp"

int main() {
    const std::string emoji = "\xf0\x9f\x8c\x8a";
    const std::string binary("\0\xff\x80", 3);
    const token_heal::Vocabulary vocab({"", "\xf0", "\x9f", "\x8c\x8a", emoji, "\r\n", "\t",
                                        "  ", "if", "\t  if", binary.substr(0, 1),
                                        binary.substr(1), binary, " ", "  if"});
    token_heal::SpeculativeHealReconciler matcher(vocab, 64, 16);
    const test::Ids prompt{5, 1, 2};
    const test::Ids draft{3, 5, 6, 7, 8, 10, 11};
    const auto utf8 = matcher.heal(prompt, draft, 2);
    test::check(utf8 && utf8->exact_match);
    test::check(test::same(utf8->reconciled_tokens, {5, 4, 5, 9, 12}));
    test::check(test::decode(vocab, utf8->reconciled_tokens) ==
                "\r\n" + emoji + "\r\n\t  if" + binary);
    test::check(utf8->draft_boundaries[0].intra_token == 2);
    test::check(utf8->draft_boundaries[6].intra_token == 1);
    test::check(utf8->token_offsets.back() == 16);

    const auto indent = matcher.reconcile(test::Ids{5, 6, 7}, test::Ids{8}, "if", 2);
    test::check(indent && test::same(indent->reconciled_tokens, {5, 9}));
    const auto nul = matcher.prepare(test::Ids{10}, 1);
    test::check(nul.prefix_bytes.size() == 1 && token_heal::mask_contains(nul.mask, 12));
    const auto invalid_utf8 = matcher.heal(test::Ids{10}, test::Ids{11}, 1);
    test::check(invalid_utf8 && test::decode(vocab, invalid_utf8->reconciled_tokens) == binary);

    const test::Ids blanks{0, 0, 0};
    const auto empty = matcher.heal(blanks, blanks, 2);
    test::check(empty && empty->exact_match && empty->matched_draft_tokens == 3);
    test::check(empty->matched_bytes == 0 && empty->rollback_token == 1);
    test::check(test::same(empty->reconciled_tokens, {0}));
    const auto literal = matcher.verify(blanks, test::Ids{0, 13, 0}, test::Ids{0, 13, 0}, 0);
    test::check(literal && literal->exact_match && literal->rollback_token == 6);
    test::check(literal->draft_boundaries[0].token_index == 4);
    test::check(literal->draft_boundaries[1].token_index == 4);
    test::check(literal->draft_boundaries[2].token_index == 6);
    test::Mask mask(vocab.mask_words());
    matcher.write_step_mask(2, mask);
    test::check(mask[0] == 1);

    const token_heal::Vocabulary none({});
    token_heal::SpeculativeHealReconciler zero(none, 0, 0);
    const auto nothing = zero.reconcile({}, {}, {}, 0);
    test::check(nothing && nothing->exact_match && nothing->reconciled_tokens.empty());
    test::check(nothing->rollback_byte() == 0 && nothing->draft_boundaries.size() == 1);
}
