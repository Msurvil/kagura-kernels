// SPDX-License-Identifier: MIT
#include "structured_json_dfa.hpp"
#include "../bench/workload.hpp"
#include "reader.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <iostream>
#include <new>
#include <stdexcept>
#include <utility>

// Count ordinary C++ allocations even in optimized builds.
static std::size_t allocations = 0;
void* operator new(std::size_t n) {
    ++allocations;
    if (void* p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}
void* operator new[](std::size_t n) { return ::operator new(n); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

namespace {
using namespace structured_json_dfa;
using namespace std::string_view_literals;

[[noreturn]] void failed(int line, std::string_view expr) {
    std::cerr << "test.cpp line " << line << " failed " << expr << '\n';
    std::exit(1);
}
#define CHECK(expr) do { if (!(expr)) failed(__LINE__, #expr); } while (false)

template<class F>
void expect_error(F f) {
    try { f(); }
    catch (const std::invalid_argument&) { return; }
    failed(__LINE__, "expected invalid_argument");
}

bool simulate(ConstraintState& state, std::string_view input) {
    for (char c : input) {
        auto next = advance_byte(state, static_cast<std::uint8_t>(c));
        if (!next) return false;
        state = *next;
    }
    return true;
}

void check(const Schema& schema, std::string_view document, bool expected) {
    auto first = schema.initial_state();
    auto second = first;
    const auto valid_prefix = simulate(first, document);
    CHECK(valid_prefix == consume(second, document));
    CHECK(valid_prefix == allows_token(schema.initial_state(), document));
    CHECK((valid_prefix && is_complete(first)) == expected);
    CHECK((valid_prefix && is_complete(second)) == expected);
    if (expected) CHECK(Reader(document).valid());
}

void cases(std::string_view code, std::initializer_list<std::string_view> valid,
           std::initializer_list<std::string_view> invalid) {
    const auto schema = Schema::compile(code);
    for (auto doc : valid) check(schema, doc, true);
    for (auto doc : invalid) check(schema, doc, false);
}

void compiler() {
    for (auto bad : {
        "", "[]", "null", "{}", "{", R"({"type":"integer",})", R"({"type":"null"}null)",
        R"({"type":"no"})", R"({"type":"string","pattern":""})", R"({"type":"array"})",
        R"({"type":"integer","type":"null"})", R"({"type":"integer","\u0074ype":"null"})",
        R"({"type":"object","additionalProperties":true})", R"({"type":"object","required":["x"]})",
        R"({"type":"object","properties":[]})", R"({"type":"object","properties":{"x":false}})",
        R"({"type":"object","properties":{"x":{"type":"null"}},"required":["x","x"]})",
        R"({"type":"array","items":{"type":"null"},"minItems":3,"maxItems":2})",
        R"({"type":"array","items":{"type":"null"},"minItems":-1})",
        R"({"type":"string","enum":[]})", R"({"type":"string","enum":["x","\u0078"]})",
        R"({"type":"string","enum":[1]})", R"({"type":"string","enum":["\ud800"]})",
        R"({"type":"string","enum":["x"],"minLength":2})",
        R"({"type":"string","minLength":2,"maxLength":1})",
        R"({"type":"string","minLength":18446744073709551616})",
        R"({"type":"string","maxLength":01})", R"({"type":"string","minLength":1.1})",
        R"({"type":"string","minLength":true})", R"({"type":"null","minLength":1})",
        R"({"oneOf":[]})", R"({"anyOf":true})", R"({"oneOf":[{"type":"null"}],"type":"null"})",
        R"({"oneOf":[{"type":"boolean"},{"type":"boolean"}]})",
        R"({"anyOf":[{"type":"object"},{"type":"object"}]})",
        R"({"anyOf":[{"type":"string"},{"enum":["x"]}]})"
    }) expect_error([&] { (void)Schema::compile(bad); });

    std::string deep = R"({"type":"integer"})";
    for (std::size_t i = 0; i < max_depth; ++i) deep = R"({"type":"array","items":)" + deep + "}";
    check(Schema::compile(deep), std::string(max_depth, '[') + "-1" + std::string(max_depth, ']'), true);
    expect_error([&] { (void)Schema::compile(R"({"type":"array","items":)" + deep + "}"); });

    std::string keys = R"({"type":"object","properties":{)";
    for (std::size_t i = 0; i < max_properties; ++i) {
        if (i) keys += ',';
        keys += '"' + std::to_string(i) + R"(":{"type":"null"})";
    }
    const auto many = Schema::compile(keys + R"(},"required":["63"]})");
    check(many, R"({"63":null,"6":null})", true);
    check(many, R"({"6":null})", false);
    expect_error([&] { (void)Schema::compile(keys + R"(,"last":{"type":"null"}}})"); });
}

void syntax() {
    cases(R"({"type":"number"})",
          {"0", "-0", " 2 ", "-123456789", "12.00", "0.1", "1E9", "-1.2e+345", "0e-0",
           "9999999999999999999999999999999999999999999999999999999999999"},
          {"", "-", "01", "-00", "0.", ".2", "+1", "1e", "1e+", "1.2.3", "1e--3", "1e3.2",
           "1.e1", "1e2e3", "NaN", "Infinity", "0x1", "1 2", "\v1", "1\f", "1\n,","1\0"sv});
    cases(R"({"type":"integer"})", {"0","-1","  123\n"}, {"1.0","1E0","00","true","\"1\""});
    cases(R"({"type":"boolean"})", {"true"," \r\tfalse\n"}, {"True","fa lse","t","fals","truefalse","1"});
    cases(R"({"type":"null"})", {"null"," null\t"}, {"nil","NULL","nul"," null 0","n ull"});
    auto s = Schema::compile(R"({"type":"number"})");
    auto st = s.initial_state();
    CHECK(!is_complete(st));
    CHECK(consume(st, "0") && is_complete(st));
    CHECK(!consume(st, "1"));
    CHECK(consume(st, "e-") && !is_complete(st));
    CHECK(!consume(st, " "));
    CHECK(consume(st, "0 ") && is_complete(st));
    CHECK(!consume(st, "e+2"));
}

void containers() {
    for (auto task : {workload::weather, workload::search})
        check(Schema::compile(task.schema), task.document, true);
    cases(R"({"type":"object","additionalProperties":false,"required":["a","ab"],
          "properties":{"a":{"type":"integer"},"ab":{"type":"array","items":{"type":"boolean"},
          "minItems":1,"maxItems":2},"":{"type":"null"}}})",
          {R"({"a":2,"ab":[true]})", R"( { "ab" : [false, true], "a":-3,"":null } )",
           R"({"":null,"\u0061b":[false],"a":0})"},
          {"{}", R"({"a":2})", R"({"ab":[true]})", R"({"a":1,"ab":[]})",
           R"({"a":1,"ab":[true,false,true]})", R"({"a":2,"ab":[null]})",
           R"({"a":2,"ab":[true],"abc":null})", R"({"a":1,"\u0061":3,"ab":[true]})",
           R"({"a":1,"ab":[true],})", R"({"a":1 "ab":[true]})", R"({"a"::1,"ab":[true]})",
           R"({"a":1,"ab":[true,]})", R"({"a":1,"ab":[,true]})", R"({"a"1,"ab":[true]})",
           R"({a:1,"ab":[true]})", R"({"a":1,"ab":[true]}})"});
    cases(R"({"type":"array","items":{"type":"array","items":{"type":"number"}}})",
          {"[]", "[[], [0,1e+2,-3.5], []]", "[[1]]"}, {"[1]", "[[1,]]", "[[1][2]]", "[[]", "[[0 2]]"});
    cases(R"({"type":"array","maxItems":0,"items":{"type":"boolean"}})", {"[ ]"}, {"[true]","[,]"});
    cases(R"({"type":"object","properties":{}})", {"{}","{ }"}, {R"({"":null})","{,}"});
    const auto schema = Schema::compile(R"({"type":"object","properties":{"x":{"type":"null"}}})");
    CHECK(!allows_token(schema.initial_state(), R"({"x":null,)"));
    const auto arr = Schema::compile(R"({"type":"array","items":{"type":"integer"},"maxItems":1})");
    CHECK(!allows_token(arr.initial_state(), "[1,"));
}

void strings() {
    cases(R"({"type":"string"})",
          {R"("")", R"("\"\\\/\b\f\n\r\t\u0000")", R"("\uD800\uDC00\udbff\udfff")",
           "\"\xc2\x80\xe0\xa0\x80\xed\x9f\xbf\xf0\x90\x80\x80\xf4\x8f\xbf\xbf\""},
          {R"(")", R"("\q")", R"("\x00")", R"("\u123")", R"("\udc00")", R"("\ud800x")",
           R"("\ud800\u0020")", R"("\udfff\ud800")", "\"\0\""sv, "\"\n\"", "\"\t\"",
           "\"\xc0\x80\"", "\"\xe0\x80\x80\"", "\"\xf0\x80\x80\x80\"", "\"\xf4\x90\x80\x80\"",
           "\"\xed\xa0\x80\"", "\"\x80\"", "\"\xf5\x80\x80\x80\"", "\"\xc2\""});
    cases(R"({"type":"string","minLength":1,"maxLength":1})",
          {R"("a")", R"("\n")", R"("\ud83d\ude03")", "\"\xf0\x9f\x98\x83\""},
          {R"("")", R"("a\u0000")", R"("e\u0301")", R"("\t\n")"});
    cases(R"({"type":"string","enum":["","x","xy","\u00e9","\ud83d\ude03","\n"]})",
          {R"("")", R"("\u0078")", R"("xy")", "\"\xc3\xa9\"", "\"\xf0\x9f\x98\x83\"", R"("\u000a")"},
          {R"("xyz")", R"("z")", R"("\u00ea")", R"("\ud83d\ude04")"});
    cases(R"({"type":"string","enum":["","a","ab","abc"],"minLength":1,"maxLength":2})",
          {R"("a")",R"("ab")"}, {R"("")", R"("abc")"});
    auto e = Schema::compile(R"({"enum":["a","\ud83d\ude03"]})");
    for (auto bad : {R"("b)", R"("a\)", R"("\u1)", R"("\ud83d\ude1)", "\"\xf0\x90", "\"\xc3"})
        CHECK(!allows_token(e.initial_state(), bad));
    auto s = Schema::compile(R"({"type":"string","maxLength":0})");
    CHECK(!allows_token(s.initial_state(), R"("\)"));
    CHECK(!allows_token(s.initial_state(), "\"\xe2"));
    check(s, R"("")", true);
}

void unions() {
    cases(R"({"oneOf":[{"type":"null"},{"type":"boolean"},{"type":"array","items":{"type":"integer"}},
          {"type":"object","properties":{"a":{"anyOf":[{"type":"number"},{"type":"string"}]}}}]})",
          {"false","null","[2,3]",R"({"a":1.3})",R"({"a":"ok"})","{}"},
          {R"("null")","123","[1.2]",R"({"a":null})",R"({"a":[]})"});
    cases(R"({"oneOf":[{"type":"number"},{"type":"integer"}]})",
          {"1.2","-0e0","3.0"}, {"1","0 ","false"});
    cases(R"({"anyOf":[{"type":"number"},{"type":"integer"}]})",
          {"1.2","42"}, {"true"});
    cases(R"({"oneOf":[{"enum":["x","y","z"]},{"enum":["x","z","w"]},{"enum":["z"]}]})",
          {R"("y")",R"("w")"}, {R"("x")",R"("z")"});
    cases(R"({"anyOf":[{"enum":["x","y"]},{"enum":["x","z"]}]})",
          {R"("x")",R"("y")",R"("z")"}, {R"("a")"});
}

void rollback() {
    auto schema = Schema::compile(workload::weather.schema);
    auto st = schema.initial_state();
    constexpr auto prefix = R"({"name":"forecast","arguments":{"cities":[{"city":"\ud83d)"sv;
    CHECK(consume(st, prefix));
    const auto saved = st;
    CHECK(!consume(st, R"(\ude03","city":false)"));
    const auto tails = {R"(\ude03"}],"units":"metric","days":3}})",
                        R"(\ude04","elevation":2e1}],"days":1,"units":"imperial"}})"};
    for (auto tail : tails) {
        CHECK(consume(st, tail) && is_complete(st));
        check(schema, std::string(prefix) + tail, true);
        st = saved;
        CHECK(!is_complete(st));
    }
    const auto moved = std::move(schema);
    CHECK(consume(st, *tails.begin()) && is_complete(st));
    check(moved, workload::weather.document, true);
}

bool bit(std::span<const std::uint64_t> mask, std::size_t i) {
    return ((mask[i / 64] >> (i % 64)) & 1) != 0;
}

void parity() {
    auto vocab = workload::vocabulary(4096);
    vocab[260] = "";
    vocab[261] = "";
    vocab[262] = "abc";
    vocab[263] = "abc";
    vocab[264] = "abc\"";
    vocab[265] = "\x80\x80";
    vocab[266] = R"(\ud83d\ude03)";
    vocab[267] = "\0x"sv;
    vocab[268] = R"({"name":"forecast","arguments":{"cities":[)";
    vocab[269] = "1234";
    std::mt19937 rng(14);
    for (std::size_t i = 270; i < 1536; ++i) {
        vocab[i].resize(1 + rng() % 12);
        for (auto& c : vocab[i]) c = static_cast<char>(rng() & 255);
    }
    const TokenMasker masker(vocab);
    CHECK(masker.word_count() == 64);
    std::vector<std::uint64_t> mask(masker.word_count());
    const auto verify = [&](const auto& state) {
        CHECK(masker.fill_mask(state, mask));
        for (std::size_t i = 0; i < vocab.size(); ++i) {
            auto copy = state;
            CHECK(bit(mask, i) == simulate(copy, vocab[i]));
        }
    };
    for (auto task : {workload::weather, workload::search,
         workload::Case{"short", R"({"type":"string","maxLength":15})", R"("0123456789abcde")"},
         workload::Case{"escapes", R"({"type":"array","items":{"type":"string"}})",
                         "[\"\\ud83d\\ude03\",\"\xc3\xa9\xf0\x90\x80\x80\",\"\\t\"]"},
         workload::Case{"enum", R"({"enum":["\ud83d\ude03"]})", R"("\ud83d\ude03")"}}) {
        const auto schema = Schema::compile(task.schema);
        auto state = schema.initial_state();
        verify(state);
        for (char c : task.document) {
            CHECK(consume(state, std::string_view(&c, 1)));
            verify(state);
        }
        CHECK(is_complete(state));
    }

    const auto str = Schema::compile(R"({"type":"string"})");
    auto state = str.initial_state();
    CHECK(consume(state, "\""));
    std::vector<std::string> many(65, "abc");
    many[64] = std::string(max_token_bytes, 'x');
    const TokenMasker odd(many);
    many.clear();
    std::uint64_t small[] = {42};
    CHECK(!odd.fill_mask(state, small) && small[0] == 42);
    std::uint64_t larger[] = {0, 99, 123};
    CHECK(odd.fill_mask(state, larger));
    CHECK(larger[0] == ~std::uint64_t{0} && larger[1] == 1 && larger[2] == 123);
    CHECK(odd.fill_mask(str.initial_state(), larger));
    CHECK(larger[0] == 0 && larger[1] == 0);
    const TokenMasker empty(std::span<const std::string_view>{});
    CHECK(empty.word_count() == 0 && empty.fill_mask(state, {}));
    std::string longest(max_token_bytes, ' ');
    const std::string_view views[] = {longest, " ", " \t", ""};
    CHECK(TokenMasker(views).fill_mask(str.initial_state(), small) && small[0] == 15);
    longest += ' ';
    const std::string_view too_long[] = {longest};
    expect_error([&] { (void)TokenMasker(too_long); });
}

void random_walk() {
    constexpr auto code = R"({
        "type":"object","required":["args","mode"],"additionalProperties":false,
        "properties":{
            "args":{"type":"array","minItems":1,"maxItems":4,
                "items":{"anyOf":[{"type":"string","maxLength":5},{"type":"number"},
                                   {"type":"null"},{"type":"boolean"},
                                   {"type":"object","properties":{"k":{"type":"integer"}}}]}},
            "mode":{"type":"string","enum":["red","green","\ud83d\ude03",""]},
            "note":{"type":"string","minLength":1,"maxLength":4}
        }})";
    const auto schema = Schema::compile(code);
    const TokenMasker masker(workload::vocabulary(256));
    std::mt19937 rng(7654);
    std::array<std::uint64_t, 4> mask{};
    std::array<std::uint8_t, 256> choices{};
    for (int run = 0; run < 500; ++run) {
        auto state = schema.initial_state();
        std::string document;
        while (!is_complete(state)) {
            CHECK(document.size() < 4096);
            CHECK(masker.fill_mask(state, mask));
            std::size_t count = 0;
            for (std::size_t i = 0; i < choices.size(); ++i) {
                if (bit(mask, i)) choices[count++] = static_cast<std::uint8_t>(i);
            }
            CHECK(count > 0);
            const auto byte = choices[rng() % count];
            const auto next = advance_byte(state, byte);
            CHECK(next.has_value());
            state = *next;
            document.push_back(static_cast<char>(byte));
        }
        CHECK(Reader(document).valid());
        auto replay = schema.initial_state();
        CHECK(consume(replay, document) && is_complete(replay));
    }
}

void allocation_test() {
    const auto schema = Schema::compile(workload::search.schema);
    const TokenMasker masker(workload::vocabulary(4096));
    std::vector<std::uint64_t> mask(masker.word_count());
    const auto before = allocations;
    auto state = schema.initial_state();
    for (char c : workload::search.document) {
        const auto saved = state;
        CHECK(masker.fill_mask(saved, mask));
        const auto next = advance_byte(saved, static_cast<std::uint8_t>(c));
        CHECK(next.has_value());
        CHECK(allows_token(saved, std::string_view(&c, 1)));
        CHECK(consume(state, std::string_view(&c, 1)));
        state = *next;
    }
    CHECK(is_complete(state));
    CHECK(allocations == before);
}

} // namespace

int main(int argc, char** argv) {
    CHECK(argc == 2);
    const std::string_view test = argv[1];
    if (test == "compiler") compiler();
    else if (test == "syntax") syntax();
    else if (test == "containers") containers();
    else if (test == "strings") strings();
    else if (test == "unions") unions();
    else if (test == "rollback") rollback();
    else if (test == "parity") parity();
    else if (test == "random") random_walk();
    else if (test == "allocations") allocation_test();
    else return 1;
}
