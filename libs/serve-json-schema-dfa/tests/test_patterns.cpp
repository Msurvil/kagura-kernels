#include "check.hpp"

int main() {
    using serve_json::Dfa;
    auto code = Dfa::compile(R"json({"type":"string","pattern":"^(?:ID|ref)-[A-Z]{2}\\d{2,4}$"})json");
    for (auto v : {R"("ID-AZ12")", R"("ref-XY009")", R"("ID-\u0041B1234")"})
        test::document(code, v, true);
    for (auto v : {R"("ID-A12")", R"("ID-XY1")", R"("ref-AA12345")", R"("id-AA10")",
                   R"("!ID-AA00")", R"("ID-AA12\n")"})
        test::document(code, v, false);
    auto first = code.next_bytes(test::prefix(code, "\""));
    test::check(first.count() == 3 && first['I'] && first['r'] && first['\\']);
    auto suffix = test::prefix(code, "\"ref-AA12");
    test::check(code.accepting(suffix) == false);
    auto next = code.next_bytes(suffix);
    test::check(next.count() == 12 && next['"'] && next['0'] && next['\\']);
    test::check(!code.advance(suffix, "\\u004"));
    auto unanchored = Dfa::compile(R"({"pattern":"(ab|z+)[^0-9]x?"})");
    test::document(unanchored, R"("xxab3 zz\n!")", true);
    test::document(unanchored, R"("ab0z1")", false);
    auto start_end = Dfa::compile(R"({"pattern":"^pre|post$"})");
    test::document(start_end, R"("preabc")", true);
    test::document(start_end, R"("abcpost")", true);
    test::document(start_end, R"("abcprepostz")", false);
    auto unicode = Dfa::compile(R"({"pattern":"^[\u03b1-\u03c9]+.\\s\\w\\x21$"})");
    test::document(unicode, R"("\u03b1\u03c9\ud83d\ude00\tZ!")", true);
    test::document(unicode, R"("\u03b1\n 1!")", false);
    auto combined = Dfa::compile(R"({"enum":["b","cab","abc","ab"],"pattern":"^a(b|c)+"})");
    test::document(combined, R"("ab")", true);
    test::document(combined, R"("abc")", true);
    test::document(combined, R"("cab")", false);
    test::document(combined, R"("ac")", false);
    auto repetitions = Dfa::compile(R"json({"pattern":"^((a|b)*c){2,}$"})json");
    test::document(repetitions, "\"cc\"", true);
    test::document(repetitions, "\"abcacbc\"", true);
    test::document(repetitions, "\"aac\"", false);
    auto only_empty = Dfa::compile(R"({"pattern":"^$"})");
    test::document(only_empty, "\"\"", true);
    test::document(only_empty, "\"x\"", false);
    for (auto spec : {R"({"pattern":"[z-a]"})", R"({"pattern":"["})",
                      R"({"pattern":"a{4,2}"})", R"({"pattern":"a{1025}"})",
                      R"({"pattern":"a**"})", R"({"pattern":"\\1"})",
                      R"json({"pattern":"(?=a)"})json", R"({"type":"string","pattern":"a^b"})",
                      R"({"pattern":"a("})", R"({"pattern":"\\uDC00"})"})
        test::throws<serve_json::SchemaError>([&] { Dfa::compile(spec); });
    return 0;
}
