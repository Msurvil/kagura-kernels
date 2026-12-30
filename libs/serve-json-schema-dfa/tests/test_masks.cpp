#include "check.hpp"

#include <algorithm>

int main() {
    using serve_json::Dfa;
    using serve_json::TokenMaskEngine;
    auto dfa = Dfa::compile(R"({"type":"object","properties":{"a":{"enum":["red","rose"]}},
                               "required":["a"],"additionalProperties":false})");
    std::vector<std::string> vocab = {
        "", " ", "{", "}", "{\"a", "{\"b", "{\"a\":", "{\"a\":\"r", "{\"a\":\"red\"}",
        "{\"a\":\"red\"}x", "\"", "ose", "ed\"}", "ose\"}", "ed\",", "e", "\\u0065",
        "ed\"} ", "ed\"}[]", std::string("\0",1), "\n", "ed\"}", "ed\"", "eD"
    };
    TokenMaskEngine engine(dfa, vocab, 1);
    test::check(engine.mask_words() == 1 && engine.vocab_size() == vocab.size());
    std::vector<std::uint64_t> mask(3, ~std::uint64_t{0});
    auto s = engine.start();
    auto expect = [&](std::initializer_list<unsigned> expected) {
        engine.compute_mask(s, mask);
        std::uint64_t want = 0;
        for (unsigned i : expected) want |= std::uint64_t{1} << i;
        test::check(mask[0] == want && !mask[1] && !mask[2]);
    };
    expect({0,1,2,4,6,7,8,20});
    test::check(!engine.advance_token(s, 9) && !engine.advance_token(s, vocab.size()));
    test::check(engine.advance_token(s, 7));
    expect({0,11,12,13,15,16,17,21,22});
    test::check(!engine.advance_token(s, 14) && !engine.advance_token(s, 18));
    expect({0,11,12,13,15,16,17,21,22});
    test::check(engine.advance_token(s, 13) && engine.accepting(s));
    expect({0,1,20});
    test::check(engine.advance_token(s, 0) && engine.accepting(s));
    test::throws<std::invalid_argument>([&] { engine.compute_mask(s, {}); });
    test::throws<std::invalid_argument>([&] { engine.compute_mask({}, mask); });
    test::throws<std::invalid_argument>([&] { TokenMaskEngine invalid(dfa, {}); });
    test::throws<std::invalid_argument>([&] {
        TokenMaskEngine invalid(dfa, std::vector<std::string>(65537));
    });

    for (std::size_t size : {1u, 63u, 64u, 65u, 1024u, 65535u, 65536u}) {
        std::vector<std::string> words(size);
        for (std::size_t i = 0; i < size; ++i) words[i] = i % 3 == 0 ? "x" : "{";
        TokenMaskEngine big(dfa, std::move(words), 5);
        std::vector<std::uint64_t> out(big.mask_words(), ~std::uint64_t{0});
        big.compute_mask(big.start(), out);
        test::check(out.size() == (size + 63) / 64);
        for (std::size_t i = 0; i < out.size() * 64; ++i)
            test::check(test::bit(out, i) == (i < size && i % 3 != 0));
    }
    std::vector<std::string> chain;
    for (std::size_t i = 1; i <= 200; ++i) chain.emplace_back(i, ' ');
    chain.push_back(std::string(170, ' ') + "}");
    TokenMaskEngine long_prefix(dfa, chain, 0);
    mask.resize(long_prefix.mask_words());
    long_prefix.compute_mask(long_prefix.start(), mask);
    for (std::size_t i = 0; i < chain.size(); ++i) test::check(test::bit(mask, i) == (i < 200));
    return 0;
}
