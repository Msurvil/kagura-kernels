#include "support.hpp"

int main() {
    using token_heal::mask_contains;
    std::vector<std::string> pieces(130, "unused");
    pieces[0] = "a";
    pieces[1] = "abc";
    pieces[2] = "abcde";
    pieces[3] = "de";
    pieces[4] = "abx";
    pieces[5] = "abcd"; // No token can encode the remaining "e".
    pieces[6] = "cde";
    pieces[7] = "";
    pieces[63] = "ab";
    pieces[64] = "ab";
    pieces[127] = "bcde";
    pieces[129] = "de";
    const token_heal::Vocabulary vocab(pieces);
    test::Mask mask(vocab.mask_words(), ~token_heal::MaskWord{0});
    test::check(mask.size() == 3);
    vocab.write_prefix_mask("ab", mask);
    test::check(mask == test::Mask{(token_heal::MaskWord{1} << 63) | 0x36, 1, 0});
    test::check(mask_contains(mask, 63) && mask_contains(mask, 64));
    test::check(!mask_contains(mask, 65) && !mask_contains(mask, UINT32_MAX));
    vocab.write_prefix_mask("", mask);
    test::check(mask[2] == 3 && mask_contains(mask, 127));
    vocab.write_prefix_mask("absent", mask);
    test::check(mask == test::Mask{0, 0, 0});

    token_heal::SpeculativeHealReconciler matcher(vocab, 32, 16);
    const test::Ids prompt{0, 63};
    const test::Ids draft{6};
    const auto result = matcher.verify(prompt, draft, test::Ids{1, 3}, 1);
    test::check(result && result->exact_match);
    matcher.write_step_mask(0, mask);
    test::check(mask == test::Mask{(token_heal::MaskWord{1} << 63) | 6, 1, 0});
    matcher.write_step_mask(1, mask);
    test::check(mask == test::Mask{0x88, 0, 2});
    const auto alternate = matcher.verify(prompt, draft, test::Ids{64, 6}, 1);
    test::check(alternate && alternate->exact_match);
    matcher.write_step_mask(1, mask);
    test::check(mask == test::Mask{0xc0, 0, 0});

    // The same bytes permit a shorter first token only when no prefix forces "ab".
    const auto free = matcher.reconcile({}, {}, "abcde", 0);
    test::check(free && test::same(free->reconciled_tokens, {2}));
    matcher.write_step_mask(0, mask);
    test::check(mask_contains(mask, 0) && mask_contains(mask, 7));
    test::check(!mask_contains(mask, 4) && !mask_contains(mask, 5));
}
