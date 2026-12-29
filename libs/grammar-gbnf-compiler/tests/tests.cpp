// SPDX-License-Identifier: MIT
#include <gbnf/gbnf.hpp>
#include "../examples/grammars.hpp"

#include <array>
#include <initializer_list>
#include <iostream>
#include <random>
#include <utility>
#include <vector>

namespace {

using gbnf::Grammar;
using gbnf::GrammarState;
using gbnf::Vocabulary;
using namespace std::string_view_literals;

void check(bool ok, std::string_view message) {
    if (!ok) throw std::runtime_error(std::string(message));
}

#define CHECK(condition) check((condition), "line " + std::to_string(__LINE__) + " " #condition)

template<class Error, class Function>
void expect_throw(Function test) {
    try {
        test();
    } catch (const Error&) {
        return;
    }
    throw std::runtime_error("expected an exception");
}

bool simulate(GrammarState state, std::string_view input, bool require_end) {
    for (char c : input) {
        if (!state.advance_byte(static_cast<std::uint8_t>(c))) return false;
    }
    return !require_end || state.can_finish();
}

void examples_test(std::string_view source,
                   std::initializer_list<std::string_view> valid,
                   std::initializer_list<std::string_view> invalid) {
    const auto initial = Grammar::compile(source).start();
    for (auto input : valid) {
        check(simulate(initial, input, true), "unexpected rejection of [" + std::string(input) + "]");
    }
    for (auto input : invalid) {
        check(!simulate(initial, input, true), "unexpected acceptance of [" + std::string(input) + "]");
    }
}

void arithmetic() {
    examples_test(examples::arithmetic,
        {"1", "  -1.5 + (2 * 3) / 4 ", "-(0- -1)", "42\t/(-3.0)", "((2))"},
        {"", "  ", "1+", "*2", "()", "(1", "1)", "1 2", "2.", ".2", "1a", "2**3"});
}

void csv() {
    examples_test(examples::csv,
        {"", ",,", "a,b,c", "a,,c\r\n1,2,3\n", "\"a,b\",\"\"",
         "\"line\nbreak\",\"two\"\"quotes\"", "a\n\nb,"},
        {"a\"b", "\"open", "\"done\"x", "x\ry", "\"\"\""});
}

void json() {
    examples_test(examples::json,
        {"{}", "[ ]", " \t[1,-0,2.5,-1.2e+34,0E0]\n",
         R"({"a":[true,false,null,{"b":{}}],"c":[]})",
         R"(["\u04aF","\\","\/","\n\b\r\f\t","\""])"},
        {"", "true", "[", "{\"x\":}", "{x:2}", "[01]", "[1,]", "[,2]", "[+1]", "[.5]",
         "[1.]", "[1e-]", "[\"a\nb\"]", R"(["\q"])", R"(["\u00g0"])", "[]{}",
         R"({"a":true,})", R"({"a" 1})", "[null false]", "[{]}"});
}

void ini() {
    examples_test(examples::ini,
        {"k=v", "[main]\r\nport = 303\r\n", "a_b=1\n[a-b]\nname = \"a b\"\nfile=./out",
         "quote=\"a\\\"b\""},
        {"", "key", "no value=", "=1", "[x]\n", "a=1\n\n", "k=\"x", "k=a b", "a=,b"});
}

void sql() {
    examples_test(examples::sql,
        {"SELECT * FROM t", "SELECT id, k FROM items WHERE id=7;",
         "SELECT _a FROM t2\nWHERE k <> 'it''s' AND n > 4 ;"},
        {"select * from t", "SELECT FROM", "SELECT *FROM t", "SELECT 1 FROM x",
         "SELECT id, FROM t", "SELECT * FROM t WHERE", "SELECT * FROM t WHERE n='bad",
         "SELECT * FROM t; SELECT * FROM x"});
}

void syntax() {
    examples_test(R"g(# grouping, multiline rules, literal comment character
root ::= (word-2 | # comment
           "z")+
         ("#" [a-z0-9]?)? # tail
word-2 ::= "ab"
         | "cd"
)g", {"z", "abzcd#9", "cd#", "zz#a"}, {"", "#", "ab#A", "cd#0z", "a"});
    examples_test("root ::= item\r\n# comment\ritem ::= \"x\"",
                  {"x"}, {"", "y"});
    examples_test(R"g(root ::= "\n\t\"\\\x41\r\b\f")g",
                  {"\n\t\"\\A\r\b\f"}, {"\\n", "\n\t"});
    examples_test(R"g(root ::= [^"\n]+)g", {"a", "#\t", "\0\xff"sv}, {"", "a\n", "\""});
    examples_test(R"g(root ::= [\]\-\^\\\[]+)g", {"]-^\\["}, {"a", ""});
    examples_test(R"g(root ::= [-a] [b-] [\x80-\xFF] "\x00")g",
                  {"--\x80\0"sv, "ab\xff\0"sv}, {"--\x7f\0"sv, "ab\xff"sv});
    examples_test(R"g(root ::= "" | "ab"? "c")g", {"", "c", "abc"}, {"ab", "a", "cc"});
    examples_test(R"g(root ::= "a" root? | "")g", {"", "aaa"}, {"b", "ab"});
}

void malformed(std::string_view source, std::string_view reason,
               std::size_t line = 0, std::size_t column = 0) {
    try {
        (void)Grammar::compile(source);
    } catch (const gbnf::GrammarError& error) {
        const std::string_view message(error.what());
        check(message.find(reason) != message.npos, message);
        CHECK(message.find("line ") != message.npos && message.find("column ") != message.npos);
        CHECK(error.line() > 0 && error.column() > 0);
        if (line) CHECK(error.line() == line);
        if (column) CHECK(error.column() == column);
        return;
    }
    throw std::runtime_error("unexpectedly compiled [" + std::string(source) + "]");
}

void validation() {
    malformed("", "missing 'root'");
    malformed("other ::= \"a\"", "missing 'root'");
    malformed("root := \"a\"", "::=", 1, 6);
    malformed("root ::= \"x\"\nroot ::= \"y\"", "duplicate", 2, 1);
    malformed("root ::= ok\r\nok ::= missing", "undefined rule 'missing'", 2, 8);
    malformed("root ::= \"x\"\nother ::= missing", "undefined");
    malformed("root ::= \"x\" root ::= \"a\"", "expected");
    malformed("root ::= ", "empty alternative");
    malformed("root ::= \"a\" |", "empty alternative");
    malformed("root ::= ()", "empty alternative");
    malformed("root ::= (\"x\"", "expected ')'");
    malformed("root ::= \"x\")", "unexpected");
    malformed("root ::= \"x\"**", "expected");
    malformed("root ::= \"abc\n", "unterminated", 1, 14);
    malformed(R"(root ::= "\q")", "unknown escape", 1, 12);
    malformed(R"(root ::= "\xF")", "hexadecimal", 1, 14);
    malformed("root ::= \"\\", "incomplete escape");
    malformed("root ::= [z-a]", "descending", 1, 11);
    malformed("root ::= []", "empty character");
    malformed("root ::= [a", "unterminated");
    malformed(R"(root ::= [^\x00-\xff])", "matches no bytes");
    malformed("root ::= root \"a\" | \"b\"", "left recursion", 1, 10);
    malformed("root ::= a\na ::= b? \"y\"\nb ::= root | \"x\"", "left recursion");
    malformed("root ::= nil root | \"a\"\nnil ::= \"\"", "left recursion");
    malformed("root ::= \"x\"\na ::= a", "left recursion");
    malformed("root ::= \"x\" root", "no finite derivation");
    malformed("root ::= \"\"*", "empty string", 1, 12);
    malformed("root ::= (\"x\"?)+", "empty string");
    malformed("root ::= a*\na ::= b\nb ::= \"x\" | \"\"", "empty string");
    malformed("root ::= \"x\" | (a*)+\na ::= \"y\"", "empty string");
}

using Mask = std::vector<std::uint64_t>;

Mask mask_for(const GrammarState& state, const Vocabulary& vocab) {
    Mask mask(vocab.mask_words(), ~std::uint64_t{0});
    gbnf::compute_token_mask(state, vocab, mask);
    return mask;
}

void rollback() {
    const auto grammar = Grammar::compile(examples::json);
    const std::array probes{"null"sv, "0"sv, "tr"sv, "[]"sv, "false"sv, "}"sv, "1}"sv, "[}"sv};
    const Vocabulary vocab(probes);
    auto state = grammar.start();
    const auto initial = state.snapshot();
    CHECK(state.advance_token("{\"key\":"));
    const auto middle = state.snapshot();
    const auto before = mask_for(state, vocab);
    CHECK(!state.advance_token("[1,2,]"));
    CHECK(!state.advance_byte('}'));
    CHECK(mask_for(state, vocab) == before);
    CHECK(state.advance_token("[true,{\"n\":0}]}"));
    CHECK(state.can_finish());
    const auto done = state.snapshot();
    state.restore(middle);
    CHECK(!state.can_finish());
    CHECK(mask_for(state, vocab) == before);
    auto replay = grammar.start();
    CHECK(replay.advance_token("{\"key\":"));
    for (char c : "false}"sv) {
        CHECK(mask_for(state, vocab) == mask_for(replay, vocab));
        CHECK(state.advance_byte(static_cast<std::uint8_t>(c)));
        CHECK(replay.advance_byte(static_cast<std::uint8_t>(c)));
    }
    CHECK(state.can_finish() && replay.can_finish());
    CHECK(mask_for(done, vocab) == mask_for(state, vocab));
    state.restore(initial);
    CHECK(state.advance_token("[]"));
    CHECK(!state.advance_token("[]"));
    CHECK(state.can_finish());
    CHECK(simulate(middle, "0}", true));

    auto branches = Grammar::compile("root ::= p \"x\" | p \"y\"\np ::= \"ab\"").start();
    CHECK(branches.advance_byte('a'));
    CHECK(branches.stack_count() == 2);
    CHECK(simulate(branches, "bx", true));
    CHECK(simulate(branches, "by", true));
    auto joined = Grammar::compile("root ::= (\"x\" | \"x\") \"y\"").start();
    CHECK(joined.advance_byte('x'));
    CHECK(joined.stack_count() == 1);
    auto ambiguous = Grammar::compile("root ::= (\"a\" | \"aa\")* \"!\"").start();
    CHECK(ambiguous.advance_token(std::string(500, 'a')));
    CHECK(ambiguous.stack_count() <= 4);
    CHECK(ambiguous.advance_token("!"));
    CHECK(ambiguous.can_finish() && ambiguous.stack_count() == 1);
}

void parity(const GrammarState& state, std::span<const std::string> tokens, const Vocabulary& vocab) {
    Mask reference(vocab.mask_words());
    const auto count = state.stack_count();
    const auto finish = state.can_finish();
    for (std::size_t id = 0; id < tokens.size(); ++id) {
        if (simulate(state, tokens[id], false)) {
            reference[id / 64] |= std::uint64_t{1} << (id % 64);
        }
    }
    CHECK(mask_for(state, vocab) == reference);
    CHECK(state.stack_count() == count && state.can_finish() == finish);
}

void mask() {
    std::vector<std::string> tokens{"", "a", "a", "aa", "ab", "abc", "abcd", "xy", "null",
                                    "false", "true", "1]", "[1,2]", "{\"x\":", "}}", std::string("\0x", 2)};
    for (unsigned i = 0; i < 256; ++i) tokens.emplace_back(1, static_cast<char>(i));
    std::minstd_rand rng(17);
    constexpr auto alphabet = "abcdeXYZ+-*/().,0 129\r\n\t[]{}\\\"=:;!"sv;
    while (tokens.size() < 513) {
        std::string token;
        const auto length = 2 + rng() % 6;
        while (token.size() < length) token += alphabet[rng() % alphabet.size()];
        tokens.push_back(token);
    }
    const Vocabulary vocab(tokens);
    CHECK(vocab.size() == tokens.size() && vocab.mask_words() == 9);
    auto verify_path = [&](std::string_view source, std::string_view path) {
        auto state = Grammar::compile(source).start();
        parity(state, tokens, vocab);
        for (char c : path) {
            CHECK(state.advance_byte(static_cast<std::uint8_t>(c)));
            parity(state, tokens, vocab);
        }
        CHECK(state.can_finish());
    };
    verify_path(examples::json, R"({"a":[1,2.0,true,false,null,"xy\n",{}]})");
    verify_path(examples::arithmetic, "2*(3-1.5) / -4");
    verify_path(examples::csv, "\"a,b\",c\r\n1,2");
    verify_path(examples::ini, "[a]\nk=12\n");
    verify_path(examples::sql, "SELECT * FROM t WHERE n=0;");
    verify_path(R"(root ::= [a-c] "a" | [b-d] "b" | "abc" | "")", "abc");
    verify_path(R"(root ::= [\x00-\xff]* "x")", "\0\xffx"sv);
    verify_path(R"(root ::= "")", "");
    auto state = Grammar::compile(R"(root ::= "ab")").start();
    auto short_mask = Mask(8);
    expect_throw<std::invalid_argument>([&] { gbnf::compute_token_mask(state, vocab, short_mask); });
    auto long_mask = Mask(10, ~std::uint64_t{0});
    gbnf::compute_token_mask(state, vocab, long_mask);
    CHECK(long_mask.back() == 0);
    CHECK((long_mask.front() & 0xffu) == 0x17u); // "", "a", "a", "ab"
    const Vocabulary empty(std::span<const std::string_view>{});
    CHECK(mask_for(state, empty).empty());

    // More distinct prefix states than the bounded transition cache holds.
    // Branch after it fills and revisit shorter prefixes on the way back.
    const std::string run(96, 'a');
    const auto chain = Grammar::compile("root ::= \"" + run + "\" [xy] \"!\"").start();
    const std::vector<std::string> deep{run, run + "x", run + "y!", run + "z",
                                        run + "x!?", run.substr(0, 80) + "b", "ab"};
    parity(chain, deep, Vocabulary(deep));
    for (std::size_t count : {63u, 64u, 65u}) {
        const std::vector<std::string> repeats(count, "a");
        parity(state, repeats, Vocabulary(repeats));
    }

    std::vector<std::string> large;
    for (int i = 0; i < 32768; ++i) large.push_back(std::to_string(i));
    const Vocabulary large_vocab(large);
    CHECK(large_vocab.mask_words() == 512);
    parity(Grammar::compile(R"(root ::= "1" [0-3] [0-9]+)").start(), large, large_vocab);
}

void limits() {
    auto state = Grammar::compile(R"g(root ::= "(" root ")" | "x")g", {2}).start();
    CHECK(state.advance_token("(("));
    const std::array<std::string, 4> tokens{"(", "x", "(x)", "x))"};
    parity(state, tokens, Vocabulary(tokens));
    CHECK(!state.advance_byte('('));
    CHECK(state.advance_token("x))"));
    CHECK(state.can_finish());
    auto branch = Grammar::compile(R"g(root ::= "(" root ")" | "(" "z")g", {0}).start();
    CHECK(branch.advance_token("(z") && branch.can_finish());
    auto capped = Grammar::compile("root ::= a \"b\"\na ::= \"a\"", {0});
    expect_throw<std::length_error>([&] { (void)capped.start(); });
    auto tail = Grammar::compile(R"(root ::= "x" root | "y")", {0}).start();
    CHECK(tail.advance_token(std::string(5000, 'x') + "y"));
    CHECK(tail.can_finish());

    const auto nested = [](std::size_t depth) {
        return "root ::= " + std::string(depth, '(') + "\"x\"" + std::string(depth, ')');
    };
    CHECK(simulate(Grammar::compile(nested(128)).start(), "x", true));
    malformed(nested(129), "nesting limit");
    std::string chain = "root ::= r0\n";
    for (int i = 0; i < 3000; ++i) {
        chain += "r" + std::to_string(i) + " ::= r" + std::to_string(i + 1) + "\n";
    }
    CHECK(simulate(Grammar::compile(chain + "r3000 ::= \"x\"", {0}).start(), "x", true));
    malformed(chain + "r3000 ::= root", "left recursion");
    const std::array<std::string, 1> long_token{std::string(12000, 'x')};
    auto many = Grammar::compile("root ::= \"x\"*").start();
    CHECK(mask_for(many, Vocabulary(long_token)) == Mask{1});
}

} // namespace

int main(int argc, char** argv) {
    const std::pair<std::string_view, void (*)()> suites[] = {
        {"arithmetic", arithmetic}, {"csv", csv}, {"json", json}, {"ini", ini}, {"sql", sql},
        {"syntax", syntax}, {"validation", validation}, {"rollback", rollback},
        {"mask", mask}, {"limits", limits}
    };
    if (argc != 2) return 2;
    for (auto [name, run] : suites) {
        if (name != argv[1]) continue;
        try {
            run();
            return 0;
        } catch (const std::exception& e) {
            std::cerr << name << " failed: " << e.what() << '\n';
            return 1;
        }
    }
    return 2;
}
