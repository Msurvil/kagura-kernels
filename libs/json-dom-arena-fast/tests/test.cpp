// SPDX-License-Identifier: MIT
#include "json_dom_arena_fast/json.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

namespace {
using namespace json_arena;
using namespace std::string_view_literals;
using E = ErrorCode;

std::size_t mutation_id = 0;

[[noreturn]] void failed(const char* condition, int line) {
    std::cerr << "Check failed at line " << line << " (" << condition << ")";
    if (mutation_id) std::cerr << ", mutation " << mutation_id;
    std::cerr << '\n';
    std::exit(1);
}

#define CHECK(x) do { if (!(x)) failed(#x, __LINE__); } while (false)

constexpr std::string_view valid[] = {
    "null", " \tfalse\r\n", "true", "0", "-0", "-0.0", "1.0", "-32", "1e-003",
    "1.23E+04", "0.01", "0e0", "1e0", "1.7976931348623157e308", "5e-324",
    "9223372036854775807", "-9223372036854775808", "9223372036854775808",
    "-9223372036854775809", "9007199254740993", "1.2345678901234567890123456789",
    R"("")", R"("abc")", R"(" \t\r\n\"\\\/\b\f")", R"("\u0000\u001f\u007f")",
    R"("\u007F\u0080\u07ff\u0800\ud7ff\ue000\uFFff")", R"("\uD800\uDC00")",
    R"("\udbff\udfff")", R"("\ud83c\udf0d")", R"("東京 🍎 €")",
    "[]", "{}", "[ ]", "{\r\n}", "[null, false, true, 0, 1e+2, -3.2]",
    R"({"":0,"dup":1,"dup":2,"x\u0000z":3})",
    R"([[],[{}],{},[{"a":[1,{},[]]},null],"x"])",
    R"({"id":41,"messages":[{"role":"user","content":"Line one.\nLine two: \"hi\""}]})",
    R"({"tool_calls":[{"type":"function","function":{"name":"lookup","arguments":"{\"city\":\"Oslo\"}"}}],"finish_reason":null})"
};

struct Bad {
    std::string_view input;
    ErrorCode code;
    std::size_t offset;
};

constexpr Bad invalid[] = {
    {"", E::UnexpectedEnd, 0}, {"\n  ", E::UnexpectedEnd, 3},
    {"\vfalse", E::UnexpectedToken, 0}, {"\ftrue", E::UnexpectedToken, 0},
    {"\xef\xbb\xbf{}", E::UnexpectedToken, 0}, {"/* hello */1", E::UnexpectedToken, 0},
    {"NULL", E::UnexpectedToken, 0}, {"nul", E::InvalidLiteral, 3},
    {"falseu", E::TrailingGarbage, 5}, {" tRue", E::InvalidLiteral, 2},
    {"null [0]", E::TrailingGarbage, 5}, {"false\0"sv, E::TrailingGarbage, 5},
    {"{}//c", E::TrailingGarbage, 2}, {"1 2", E::TrailingGarbage, 2},
    {"[1,]", E::TrailingComma, 3}, {R"({"key":1, })", E::TrailingComma, 10},
    {"[", E::UnexpectedEnd, 1}, {"[1", E::ExpectedCommaOrEnd, 2},
    {"[1 2]", E::ExpectedCommaOrEnd, 3}, {"[true}", E::ExpectedCommaOrEnd, 5},
    {"[,]", E::UnexpectedToken, 1}, {"[1,,2]", E::UnexpectedToken, 3},
    {"{", E::ExpectedKey, 1}, {"{1:2}", E::ExpectedKey, 1},
    {"{'a':2}", E::ExpectedKey, 1}, {R"({"a" 1})", E::ExpectedColon, 5},
    {R"({"a":})", E::UnexpectedToken, 5}, {R"({"a":1 "b":2})", E::ExpectedCommaOrEnd, 7},
    {"01", E::LeadingZero, 1}, {"-01", E::LeadingZero, 2}, {"[00]", E::LeadingZero, 2},
    {"+1", E::UnexpectedToken, 0}, {"-.2", E::InvalidNumber, 1},
    {"-", E::InvalidNumber, 1}, {"--1", E::InvalidNumber, 1},
    {".0", E::UnexpectedToken, 0}, {"1.", E::InvalidNumber, 2},
    {"0.e5", E::InvalidNumber, 2}, {"1e", E::InvalidNumber, 2},
    {"1e+", E::InvalidNumber, 3}, {"[2E-]", E::InvalidNumber, 4},
    {"0xFF", E::TrailingGarbage, 1}, {"NaN", E::UnexpectedToken, 0},
    {"Infinity", E::UnexpectedToken, 0}, {" [1e9999]", E::NumberOutOfRange, 2},
    {"1e-999", E::NumberOutOfRange, 0},
    {"\"abc", E::UnterminatedString, 4}, {"\"\\", E::InvalidEscape, 2},
    {R"("\x41")", E::InvalidEscape, 2}, {R"("\v")", E::InvalidEscape, 2},
    {R"("\u")", E::InvalidUnicodeEscape, 3}, {R"("\u1F")", E::InvalidUnicodeEscape, 5},
    {"\"\\u123", E::InvalidUnicodeEscape, 6}, {R"("\u12x4")", E::InvalidUnicodeEscape, 5},
    {R"("\ud800")", E::InvalidSurrogate, 1}, {R"("\uDfff")", E::InvalidSurrogate, 1},
    {R"("\uD800\n")", E::InvalidSurrogate, 1},
    {R"("\uD800\u0000")", E::InvalidSurrogate, 7},
    {R"("\udbff\ud800")", E::InvalidSurrogate, 7},
    {R"("\uD800\udx00")", E::InvalidUnicodeEscape, 10},
    {"\"\x80\"", E::InvalidUtf8, 1}, {"\"\xc0\x80\"", E::InvalidUtf8, 1},
    {"\"\xe0\x9f\x80\"", E::InvalidUtf8, 2}, {"\"\xed\xa0\x80\"", E::InvalidUtf8, 2},
    {"\"\xf0\x8f\x80\x80\"", E::InvalidUtf8, 2}, {"\"\xf4\x90\x80\x80\"", E::InvalidUtf8, 2},
    {"\"\xf5\x80\x80\x80\"", E::InvalidUtf8, 1}, {"\"\xc2\"", E::InvalidUtf8, 2},
    {"\"\xe1\x80", E::InvalidUtf8, 3}, {"\"\xf0\x90\x80 ", E::InvalidUtf8, 4}
};

void same_tape(const JsonTape& a, const JsonTape& b) {
    CHECK(a == b);
    if (!a.nodes().empty()) {
        CHECK(std::memcmp(a.nodes().data(), b.nodes().data(), a.nodes().size_bytes()) == 0);
    }
}

void conformance() {
    for (const auto s : valid) CHECK(parse(s));
    CHECK(parse("true").tape.root().as_bool());
    CHECK(!parse("false").tape.root().as_bool());
    CHECK(parse("null").tape.root().type() == Type::Null);
    CHECK(parse("9223372036854775807").tape.root().as_int64() == INT64_MAX);
    CHECK(parse("-9223372036854775808").tape.root().as_int64() == INT64_MIN);
    CHECK(parse("9223372036854775808").tape.root().type() == Type::Double);
    CHECK(parse("-4.25e+2").tape.root().as_double() == -425);
    CHECK(std::signbit(parse("-0.0").tape.root().as_double()));
    CHECK(parse("5e-324").tape.root().as_double() == std::numeric_limits<double>::denorm_min());
    const std::string_view esc_all = R"("\u0000\t\n\r\f\b\\\"\/")";
    const std::string_view esc_surr1 = R"("\u0041\u00a2\u20AC\uD83C\uDF0D")";
    const std::string_view esc_surr2 = R"("\udbff\udfff")";
    const std::string_view esc_surr3 = R"("\uD800\uDC00")";
    CHECK(parse(esc_all).tape.root().as_string() == "\0\t\n\r\f\b\\\"/"sv);
    CHECK(parse(esc_surr1).tape.root().as_string() == "A¢€🌍");
    CHECK(parse(esc_surr2).tape.root().as_string() == "\xf4\x8f\xbf\xbf");
    CHECK(parse(esc_surr3).tape.root().as_string() == "\xf0\x90\x80\x80");

    JsonTape tape;
    {
        std::string source = R"({"a":[{},null,[1,2]],"a":42,"b\u0000":"\u0068i"})";
        CHECK(!tape.parse(source));
        std::fill(source.begin(), source.end(), '!');
    }
    auto root = tape.root();
    CHECK(root.size() == 3 && !root.at(0));
    CHECK(root.find("a").size() == 3 && !root.find("missing"));
    CHECK(root.find("a").at(1).type() == Type::Null && !root.find("a").at(3));
    CHECK(root.find("a").at(2).at(1).as_int64() == 2);
    CHECK(root.find("b\0"sv).as_string() == "hi");
    CHECK(root.find("a").dump() == "[{},null,[1,2]]");
    auto it = root.begin();
    CHECK(it.key() == "a" && (*it++).type() == Type::Array);
    CHECK(it.key() == "a" && (*it++).as_int64() == 42);
    CHECK(it.key() == "b\0"sv && (*it++).as_string() == "hi");
    CHECK(it == root.end());
    CHECK(tape.nodes()[0].next == tape.nodes().size());
    CHECK(tape.nodes()[2].next == 8);
    CHECK(tape.strings() == "aab\0hi"sv);
    int sum = 0;
    for (const auto value : root.find("a").at(2)) sum += static_cast<int>(value.as_int64());
    CHECK(sum == 3);
    CHECK(tape.parse("[bad]"));
    CHECK(!tape.root() && tape.strings().empty() && tape.dump().empty());
    CHECK(!tape.parse("true") && tape.root().as_bool());

    // Reparse an embedded document from the arena that is about to be reused.
    const std::string_view emb1 = R"("{\"city\":\"Oslo\"}")";
    const std::string_view emb2 = R"({"arguments":"{\"count\":42}"})";
    CHECK(!tape.parse(emb1));
    CHECK(!tape.parse(tape.root().as_string()));
    CHECK(tape.root().find("city").as_string() == "Oslo");
    CHECK(!tape.parse(emb2));
    CHECK(!tape.parse(tape.root().find("arguments").as_string()));
    CHECK(tape.root().find("count").as_int64() == 42);

    // Force repeated growth, then verify that parsing again reuses both arenas.
    std::string dense = "[";
    for (int i = 0; i < 10000; ++i) dense += R"("xy",)";
    dense += "false]";
    CHECK(!tape.parse(dense));
    CHECK(tape.root().size() == 10001 && tape.nodes().size() == 10002);
    CHECK(tape.strings().size() == 20000 && tape.dump() == dense);
    const auto* nodes = tape.nodes().data();
    const auto* chars = tape.strings().data();
    CHECK(!tape.parse(dense));
    CHECK(tape.nodes().data() == nodes && tape.strings().data() == chars);
    CHECK(tape.root().at(9999).as_string() == "xy" && !tape.root().at(10000).as_bool());
}

void expect_error(std::string_view input, E code, std::size_t offset) {
    for (const auto backend : {Backend::Scalar, Backend::AVX2}) {
        const auto r = parse(input, {128, backend});
        if (r || r.error.code != code || r.error.offset != offset) {
            std::cerr << "Mismatch for input of size " << input.size()
                      << ", expected code " << static_cast<int>(code) << " at " << offset
                      << ", got " << static_cast<int>(r.error.code) << " at " << r.error.offset << '\n';
            failed("error code and byte offset", __LINE__);
        }
        CHECK(r.tape.nodes().empty() && r.tape.strings().empty());
    }
}

void errors() {
    for (auto b : invalid) expect_error(b.input, b.code, b.offset);
    for (int i = 0; i < 32; ++i) {
        const std::string s = "\"🌍" + std::string(1, static_cast<char>(i)) + "\"";
        expect_error(s, E::UnescapedControl, 5);
    }
}

void depth() {
    CHECK(parse("0", {0}));
    CHECK(parse("[]", {0}).error.code == E::DepthExceeded);
    CHECK(parse(R"({"a":1})", {1}));
    CHECK(parse(R"({"a":[]})", {1}).error.offset == 5);
    const auto nested = [](std::size_t n) { return std::string(n, '[') + "0" + std::string(n, ']'); };
    CHECK(parse(nested(128)));
    expect_error(nested(129), E::DepthExceeded, 128);
    const auto huge = nested(20000);
    const auto r = parse(huge, {20000});
    CHECK(r && r.tape.dump() == huge);
    CHECK(r.tape.nodes().size() == 20001);
    CHECK(r.tape.root().at(0).dump() == nested(19999));
    const auto s = parse(huge, {20000, Backend::Scalar});
    same_tape(r.tape, s.tape);
}

void check_dump(const JsonTape& tape, unsigned indent) {
    const auto text = tape.dump(indent);
    std::string reuse = "previous contents";
    tape.dump(reuse, indent);
    CHECK(text == reuse);
    CHECK(tape.dump(std::span<char>{}, indent) == text.size());
    std::vector<char> buf(text.size() + 3);
    for (std::size_t cap = 0; cap <= text.size() + 1; ++cap) {
        std::fill(buf.begin(), buf.end(), '~');
        const std::span<char> dst(buf.data() + 1, cap);
        CHECK(tape.dump(dst, indent) == text.size());
        const auto n = std::min(cap, text.size());
        CHECK(std::string_view(dst.data(), n) == std::string_view(text).substr(0, n));
        CHECK(buf.front() == '~' && buf[n + 1] == '~' && buf.back() == '~');
    }
    const auto r = parse(text);
    CHECK(r);
    same_tape(tape, r.tape);
}

void roundtrip() {
    for (const auto input : valid) {
        const auto r = parse(input);
        CHECK(r);
        check_dump(r.tape, 0);
        check_dump(r.tape, 2);
    }
    const auto r = parse(R"( { "k" : [1, true, {}, {"q":"x"}], "a" : [] } )");
    CHECK(r.tape.dump() == R"({"k":[1,true,{},{"q":"x"}],"a":[]})");
    CHECK(r.tape.dump(2) == R"({
  "k": [
    1,
    true,
    {},
    {
      "q": "x"
    }
  ],
  "a": []
})");
    CHECK(parse(R"("\u0000\u001B\n\/")").tape.dump() == R"("\u0000\u001b\n/")");
    CHECK(parse("-0.0").tape.dump() == "-0.0");
    CHECK(parse("10e-1").tape.dump() == "1.0");
}

void compare(std::string_view input, bool round_trip) {
    const auto scalar = parse(input, {128, Backend::Scalar});
    const auto vector = parse(input, {128, Backend::AVX2});
    CHECK(scalar.error == vector.error);
    same_tape(scalar.tape, vector.tape);
    if (scalar && round_trip) {
        const auto again = parse(scalar.tape.dump());
        CHECK(again);
        same_tape(scalar.tape, again.tape);
    } else if (!scalar) {
        CHECK(scalar.error.offset <= input.size());
        CHECK(!scalar.tape.root());
    }
}

void dispatch() {
    CHECK(resolve_backend(Backend::Scalar) == Backend::Scalar);
    CHECK(resolve_backend() == resolve_backend(Backend::AVX2));
    std::cout << "Automatic backend is "
              << (resolve_backend() == Backend::AVX2 ? "AVX2" : "Scalar") << '\n';
    for (std::size_t n = 0; n < 96; ++n) {
        const std::string spaces(n, " \r\n\t"[n % 4]);
        const std::string tail(64, ' ');
        for (const auto s : valid) {
            std::string padded = spaces;
            padded += s;
            padded += tail;
            compare(padded, true);
        }
        for (const auto& b : invalid) {
            std::string padded = spaces;
            padded += b.input;
            compare(padded, false);
            padded += tail;
            compare(padded, false);
        }
        const auto prefix = "[\"" + std::string(n, 'z');
        compare(prefix + R"(\uD834\uDD1E\\\"{}[]:,λ🌍","more",true])" + tail, true);
        compare(prefix + R"(\ud888\u0042"])" + tail, false);
        compare(prefix + "\xf0\x90\x80", false);
    }
    // Walk every byte through the vector path, both inside and outside a string.
    for (unsigned ch = 0; ch < 256; ++ch) {
        const std::string byte(1, static_cast<char>(ch));
        const std::string pad(64, ' ');
        compare("\"before" + byte + "after\"" + pad, true);
        compare("[0," + byte + "1]" + pad, true);
    }
}

std::size_t random_index(std::size_t limit) {
    static std::uint32_t state = 0x62109abdu;
    state ^= state << 13;
    state ^= state >> 17;
    state ^= state << 5;
    return state % limit;
}

void mutations() {
    static constexpr auto alphabet = "[]{}:,\\\"0123456789+-.eE \r\n\tuDfATnulr\x00\xff"sv;
    const auto byte = [] {
        if (random_index(3) == 0) return static_cast<char>(random_index(256));
        return alphabet[random_index(alphabet.size())];
    };
    const auto start = std::chrono::steady_clock::now();
    for (mutation_id = 1; mutation_id <= 20000; ++mutation_id) {
        std::string s(valid[random_index(std::size(valid))]);
        if (random_index(2)) s = std::string(random_index(64), ' ') + s + std::string(32, '\n');
        if (random_index(4) == 0) s = "[" + s + "," + s + "]";
        const auto edits = 1 + random_index(6);
        for (std::size_t i = 0; i < edits; ++i) {
            const auto pos = random_index(s.size() + 1);
            switch (random_index(6)) {
            case 0: s.insert(pos, 1, byte()); break;
            case 1: s.erase(pos, 1 + random_index(12)); break;
            case 2: s.replace(pos, 1, 1, byte()); break;
            case 3: s.insert(pos, s.substr(pos, random_index(32))); break;
            case 4: s.resize(pos); break;
            default:
                if (pos < s.size()) s[pos] ^= static_cast<char>(1u << random_index(8));
                break;
            }
        }
        compare(s, true);
    }
    const auto elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - start);
    std::cout << "20000 mutations in " << elapsed.count() << " s\n";
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    const std::string_view suite = argv[1];
    if (suite == "conformance") conformance();
    else if (suite == "errors") errors();
    else if (suite == "depth") depth();
    else if (suite == "roundtrip") roundtrip();
    else if (suite == "dispatch") dispatch();
    else if (suite == "mutations") mutations();
    else return 2;
}
