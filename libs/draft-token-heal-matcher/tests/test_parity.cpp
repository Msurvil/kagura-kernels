#include "support.hpp"

namespace test {

// Try every matching first piece and recursively reject dead ends. The oracle
// has no trie or cached reachability and only runs on short binary strings.
bool encode(const std::vector<std::string>& pieces, std::string_view bytes,
            std::size_t required, Ids& result) {
    if (bytes.empty()) {
        return required == 0;
    }
    std::size_t best_length = 0;
    for (token_heal::TokenId id = 0; id < pieces.size(); ++id) {
        const auto& piece = pieces[id];
        if (piece.size() <= best_length || piece.size() < required || !bytes.starts_with(piece)) {
            continue;
        }
        Ids tail_ids;
        if (test::encode(pieces, bytes.substr(piece.size()), 0, tail_ids)) {
            best_length = piece.size();
            result = {id};
            result.insert(result.end(), tail_ids.begin(), tail_ids.end());
        }
    }
    return best_length != 0;
}

void compare(const std::vector<std::string>& pieces, const token_heal::Vocabulary& vocab,
             token_heal::SpeculativeHealReconciler& matcher, const Ids& prompt,
             std::string_view suffix) {
    const auto prefix = test::decode(vocab, prompt);
    auto expected = prefix;
    expected.append(suffix);
    Ids oracle;
    const bool possible = test::encode(pieces, expected, prefix.size(), oracle);
    const auto result = matcher.reconcile(prompt, {}, suffix, prompt.size());
    test::check(result.has_value() == possible);
    if (!possible) {
        return;
    }
    test::check(test::same(result->reconciled_tokens, oracle));
    test::check(test::decode(vocab, result->reconciled_tokens) == expected);
    Mask mask(vocab.mask_words());
    std::string_view rest = expected;
    for (std::size_t step = 0; step < oracle.size(); ++step) {
        matcher.write_step_mask(step, mask);
        for (token_heal::TokenId id = 0; id < pieces.size(); ++id) {
            const auto& piece = pieces[id];
            Ids path;
            const bool legal = (step != 0 || piece.size() >= prefix.size()) &&
                               rest.starts_with(piece) &&
                               test::encode(pieces, rest.substr(piece.size()), 0, path);
            test::check(legal == token_heal::mask_contains(mask, id));
        }
        rest.remove_prefix(pieces[oracle[step]].size());
    }
}

} // namespace test

int main() {
    const std::string extras[]{"aa", "b", "ba", "bb"};
    const test::Ids prompts[]{{}, {1}, {1, 1}, {2, 1}};
    for (unsigned subset = 0; subset < 16; ++subset) {
        std::vector<std::string> pieces{"", "a", "ab", "bba", "abb", "ab"};
        for (unsigned bit = 0; bit < 4; ++bit) {
            if (subset & (1u << bit)) {
                pieces.push_back(extras[bit]);
            }
        }
        const token_heal::Vocabulary vocab(pieces);
        token_heal::SpeculativeHealReconciler matcher(vocab, 16, 16);
        for (unsigned code = 1; code < 128; ++code) {
            std::string suffix;
            for (auto value = code; value > 1; value >>= 1) {
                suffix += (value & 1) ? 'a' : 'b';
            }
            for (const auto& prompt : prompts) {
                test::compare(pieces, vocab, matcher, prompt, suffix);
            }
        }
    }
}
