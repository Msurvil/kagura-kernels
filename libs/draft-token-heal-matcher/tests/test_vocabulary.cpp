#include "support.hpp"

int main() {
    using token_heal::Vocabulary;
    const Vocabulary vocab({"ab", "a", "b", "abc", "", "ab", std::string("a\0", 2), ""});
    test::check(vocab.size() == 8);
    test::check(test::same(vocab.find_all_extensions(""), {4, 7, 1, 6, 0, 5, 3, 2}));
    test::check(test::same(vocab.find_all_extensions("a"), {1, 6, 0, 5, 3}));
    const auto held = vocab.find_all_extensions("ab");
    test::check(test::same(vocab.find_all_extensions("abc"), {3}));
    test::check(test::same(held, {0, 5, 3}));
    test::check(test::same(vocab.find_all_extensions(std::string("a\0", 2)), {6}));
    test::check(vocab.find_all_extensions("abcd").empty());
    test::check(vocab.find_all_extensions("xyz").empty());

    std::vector<std::string> pieces;
    for (int byte = 255; byte >= 0; --byte) {
        pieces.emplace_back(1, static_cast<char>(byte));
    }
    const Vocabulary full(pieces);
    test::check(full.mask_words() == 4);
    const auto all = full.find_all_extensions("");
    test::check(all.size() == 256);
    for (token_heal::TokenId id = 0; id < 256; ++id) {
        test::check(all[id] == 255 - id);
        test::check(test::same(full.find_all_extensions(pieces[id]), {id}));
    }
    const std::string long_piece(100000, 'x');
    const Vocabulary deep({long_piece, "x"});
    test::check(test::same(deep.find_all_extensions(long_piece), {0}));
    test::check(deep.find_all_extensions(long_piece + "x").empty());

    const Vocabulary none({});
    test::check(none.find_all_extensions("").empty());
    test::check(none.find_all_extensions("a").empty());
    test::check(none.mask_words() == 0);
    none.write_prefix_mask("", {});
}
