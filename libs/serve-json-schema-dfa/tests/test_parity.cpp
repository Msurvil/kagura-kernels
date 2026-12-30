#include "check.hpp"

#include <algorithm>
#include <random>

namespace test {

// The vocabulary excludes whitespace and escapes, so the list of complete
// documents describes every possible successful tokenization in this test.
void finite_language(const serve_json::Dfa& dfa, const std::vector<std::string>& complete,
                     const std::vector<std::string>& pieces) {
    serve_json::TokenMaskEngine engine(dfa, pieces, 3);
    std::vector<std::uint64_t> bits(engine.mask_words());
    for (const auto& word : complete) {
        for (std::size_t n = 0; n <= word.size(); ++n) {
            auto prefix = word.substr(0, n);
            auto q = test::prefix(dfa, prefix);
            test::check(engine.accepting(q) ==
                        (std::find(complete.begin(), complete.end(), prefix) != complete.end()));
            engine.compute_mask(q, bits);
            for (std::size_t i = 0; i < pieces.size(); ++i) {
                bool valid = std::any_of(complete.begin(), complete.end(),
                    [&](const std::string& v) { return v.starts_with(prefix + pieces[i]); });
                test::check(test::bit(bits, i) == valid);
                auto next = q;
                test::check(engine.advance_token(next, i) == valid);
            }
        }
    }
}

} // namespace test

int main() {
    using serve_json::Dfa;
    using serve_json::TokenMaskEngine;
    auto spec = R"({
      "type":"array","items":{"type":"object","additionalProperties":false,
        "properties":{"kind":{"enum":["a","ab","\ud83d\ude00"]},
                      "n":{"type":"integer"},"tag":{"pattern":"^[a-z]+[0-9]?$"},
                      "data":true},"required":["kind","n"]}})";
    auto dfa = Dfa::compile(spec);
    std::string doc = R"([ {"n":1.20e+2,"tag":"ab1","kind":"\ud83d\ude00"},)";
    doc += "{\"kind\":\"\xf0\x9f\x98\x80\",\"data\":[true,false,null,-0.1],\"n\":-300E-2},";
    doc += R"({"\u006e":0,"kind":"a\u0062"} ] )";
    test::document(dfa, doc, true);
    std::mt19937 random(317);
    std::vector<std::string> vocab;
    for (int i = 0; i < 256; ++i) vocab.emplace_back(1, static_cast<char>(i));
    while (vocab.size() < 1027) {
        auto offset = random() % doc.size();
        auto part = doc.substr(offset, random() % 16);
        if (!part.empty() && random() % 2) part[random() % part.size()] = static_cast<char>(random());
        vocab.push_back(part);
    }
    TokenMaskEngine cached(dfa, vocab, 7), direct(dfa, vocab, 0);
    std::vector<std::uint64_t> a(cached.mask_words()), b(a.size());
    auto s = cached.start();
    for (std::size_t pos = 0; pos <= doc.size(); ++pos) {
        direct.compute_mask(s, a);
        cached.compute_mask(s, b);
        test::check(a == b);
        std::fill(b.begin(), b.end(), 0);
        cached.compute_mask(s, b);
        test::check(a == b);
        auto next = dfa.next_bytes(s);
        for (std::size_t id = 0; id < vocab.size(); ++id) {
            if (id < 256) test::check(next[id] == test::bit(a, id));
            auto candidate = s;
            bool live = dfa.advance(candidate, vocab[id]);
            test::check(live == test::bit(a, id));
            auto other = s;
            test::check(cached.advance_token(other, id) == live);
            test::check(cached.accepting(other) == dfa.accepting(candidate));
        }
        if (pos < doc.size()) {
            auto id = static_cast<unsigned char>(doc[pos]);
            test::check(test::bit(a, id) && cached.advance_token(s, id));
        }
    }
    test::check(cached.accepting(s));

    // Exhaust the viable prefixes of a finite language on an alphabet
    // without whitespace or escapes. This oracle does not use the parser.
    auto finite = Dfa::compile(R"({"type":"string","pattern":"^(a|b){1,3}$","enum":["a","aa","ab","bba","x"]})");
    std::vector<std::string> complete = {"\"a\"","\"aa\"","\"ab\"","\"bba\""};
    std::vector<std::string> pieces = {"","a","b","x","\"","aa","a\"","ab\"","\"aa\"","\"bba\"","bb","\"\""};
    test::finite_language(finite, complete, pieces);
    auto object = Dfa::compile(R"({
        "type":"object","required":["a"],"additionalProperties":false,
        "properties":{"a":{"type":"boolean"},"ab":{"type":"null"}}
    })");
    complete = {R"({"a":true})", R"({"a":false})",
                R"({"a":true,"ab":null})", R"({"a":false,"ab":null})",
                R"({"ab":null,"a":true})", R"({"ab":null,"a":false})"};
    pieces = {"", "x", ",}", "null}", "true,", "false}", R"(,"a":)",
              R"(,"ab":)", R"("a":null)", R"({"ab":null})", R"({"a":true}x)"};
    for (const auto& word : complete)
        for (std::size_t i = 0; i < word.size(); ++i)
            for (std::size_t len = 1; len <= word.size() - i; ++len)
                pieces.push_back(word.substr(i, len));
    std::sort(pieces.begin(), pieces.end());
    pieces.erase(std::unique(pieces.begin(), pieces.end()), pieces.end());
    test::finite_language(object, complete, pieces);
    return 0;
}
