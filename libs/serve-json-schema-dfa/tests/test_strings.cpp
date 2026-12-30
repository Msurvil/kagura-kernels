#include "check.hpp"

int main() {
    using serve_json::Dfa;
    auto any = Dfa::compile(R"({"type":"string"})");
    for (auto v : {R"("")", R"("a\"b\\c\/d\b\f\n\r\t")", R"("\u0000\u001F")",
                   R"("\uD7FF\uE000\uFFFF")", R"("\ud800\udc00\uDBFF\uDfff")",
                   "\"\xc2\x80\xdf\xbf\xe0\xa0\x80\xed\x9f\xbf\xee\x80\x80\"",
                   "\"\xf0\x90\x80\x80\xf4\x8f\xbf\xbf\""})
        test::document(any, v, true);
    for (auto v : {"\"", "\"x", "\"a\nb\"", "\"\t\"", R"("\v")", R"("\u000g")",
                   R"("\ud800")", R"("\ud800\ud800")", R"("\udc00")",
                   R"("\uDFFF")", R"("\ud800\n")", R"("\uD800\u0000")",
                   "\"\x80\"", "\"\xc0\x80\"", "\"\xff\"", "\"\xe0\x9f\xbf\"",
                   "\"\xed\xa0\x80\"", "\"\xf0\x80\x80\x80\"", "\"\xf4\x90\x80\x80\"",
                   "\"\xf5\x80\x80\x80\"", "\"\xc3\""})
        test::document(any, v, false);
    test::document(any, std::string_view("\"\0\"", 3), false);
    auto s = test::prefix(any, "\"");
    for (auto invalid : {"\xc1", "\xf0\x8f", "\xe0\x80", "\xed\xa0", "\xf4\x90",
                         "\\udc", "\\ud800\\u0", "\\uD800\\uD8"})
        test::check(!any.advance(s, invalid));
    test::check(any.advance(s, "ok\"") && any.accepting(s));

    auto match = Dfa::compile(R"({"type":"string","enum":["","a","ab","\"\\/\b\n","\u0000","\ud83d\ude00"]})");
    for (auto v : {R"("")", R"("\u0061\u0062")", R"("a")", R"("\"\\\/\u0008\n")",
                   R"("\u0000")", "\"\xf0\x9f\x98\x80\"", R"("\uD83D\uDE00")"})
        test::document(match, v, true);
    for (auto v : {R"("A")", R"("ba")", R"("abc")", R"("\ud83d\ude01")", R"("\n")"})
        test::document(match, v, false);
    auto lead = test::prefix(match, "\"\xf0\x9f");
    auto next = match.next_bytes(lead);
    test::check(next.count() == 1 && next[0x98]);
    auto high = test::prefix(match, R"("\ud83d\ud)");
    next = match.next_bytes(high);
    test::check(next.count() == 2 && next['E'] && next['e']);
    auto terminal = test::prefix(match, "\"ab");
    test::check(match.next_bytes(terminal).count() == 1 && match.next_bytes(terminal)['"']);
    return 0;
}
