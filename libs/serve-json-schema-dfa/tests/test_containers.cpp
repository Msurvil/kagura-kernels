#include "check.hpp"

int main() {
    using serve_json::Dfa;
    auto any = Dfa::compile("{}");
    for (auto v : {"[]","{}", " [1.0e2, -0.00,4,-5.3E-10] ", "true", "null", "\"\"",
                   R"({"k":[{"ok":false},[],true,null,"x"],"other":{}})"})
        test::document(any, v, true);
    for (auto v : {"[", "}", "[}", "{]", "[1,]", "[,]", "[,,]", "[0 0]", "[0, ,0]",
                   "[] []", "10x", "\vnull", "1\f", R"({key:0})", R"({"a":})",
                   R"({"a":false,})", R"({,"k":1})", R"({"a" null})", "[+2]", "[1.]"})
        test::document(any, v, false);
    auto arrays = Dfa::compile(R"({
        "type":"array","items":{"type":"array","items":{"type":"boolean"}}
    })");
    for (auto v : {"[]", "[[]]", "[[],[true,false],[]]"}) test::document(arrays, v, true);
    for (auto v : {"[1]", "[false]", "[[0]]", "[[true],]", "[{}]"})
        test::document(arrays, v, false);
    auto never = Dfa::compile(R"({"items":{"enum":["a"],"pattern":"^b"}})");
    test::document(never, "[]", true);
    auto first = never.next_bytes(test::prefix(never, "["));
    test::check(first.count() == 5 && first[']'] && first[' ']);

    std::string left(serve_json::max_depth, '['), right(serve_json::max_depth, ']');
    test::document(any, left + "42" + right, true);
    test::document(any, left + "[]" + right, false);
    auto s = test::prefix(any, left);
    auto bytes = any.next_bytes(s);
    test::check(!bytes['{'] && !bytes['['] && bytes[']'] && bytes['n']);
    std::string spec = R"({"properties":{"never":{"type":"object"},"ok":true},"additionalProperties":false})";
    for (unsigned i = 1; i < serve_json::max_depth; ++i) spec = "{\"items\":" + spec + "}";
    auto deep = Dfa::compile(spec);
    auto key = test::prefix(deep, left.substr(1) + "{\"");
    test::check(!deep.next_bytes(key)['n'] && deep.next_bytes(key)['o']);
    test::check(deep.advance(key, "ok\":null}" + right.substr(1)) && deep.accepting(key));
    return 0;
}
