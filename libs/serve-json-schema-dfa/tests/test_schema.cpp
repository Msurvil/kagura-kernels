#include "check.hpp"

int main() {
    using serve_json::Dfa;
    for (auto spec : {
        "", "{", "[]", "null", "false", "{}{}", "{,}", "{\"type\":1}",
        R"({"type":"integer",})", R"({"type":"object" "required":[]})",
        R"({"type":"object","\u0074ype":"object"})", R"({"type":"\ud800"})",
        R"({"type":"unsupported"})", R"({"type":["null","string"]})",
        R"({"items":[]})", R"({"enum":[]})", R"({"enum":["x","\u0078"]})",
        R"({"enum":["a",2]})", R"({"pattern":false})", R"({"properties":null})",
        R"({"type":"object","items":true})", R"({"required":true})",
        R"({"required":[1]})", R"({"required":["a","a"]})",
        R"({"type":"object","required":["a"],"additionalProperties":false})",
        R"({"additionalProperties":0})", R"({"properties":{"a":{"minimum":0}}})",
        R"({"default":01})", R"({"examples":[-2e]})",
        R"({"type":"number","enum":["a"]})", R"({"enum":["abc"],"pattern":"^d"})"
    }) {
        test::throws<serve_json::SchemaError>([&] { Dfa::compile(spec); });
    }
    auto conditional = Dfa::compile(R"({
        "items":{"type":"boolean"}, "required":["k"], "pattern":"^ok$"
    })");
    for (auto v : {"0","null","true","[true]",R"({"k":1})",R"("ok")"})
        test::document(conditional, v, true);
    for (auto v : {"[0]","{}",R"("bad")"}) test::document(conditional, v, false);
    auto no_objects = Dfa::compile(R"({"required":["x"],"additionalProperties":false})");
    test::check(!no_objects.next_bytes(no_objects.start())['{'] && no_objects.accepts("0"));
    auto spec = R"( {"description":"escaped \u65e5", "type":"boolean",
                     "examples":[true,false], "default":true, "$comment":"ok"} )";
    auto a = Dfa::compile(spec);
    auto b = Dfa::compile(spec);
    test::document(a, " true\r\n", true);
    test::document(a, "false", true);
    for (auto value : {"null","0","True","t rue","fals","false true","[]","\"true\""})
        test::document(a, value, false);
    auto s = test::prefix(a, "tru");
    test::check(!b.advance(s, "e") && b.next_bytes(s).none());
    auto copy = a;
    test::check(copy.advance(s, "e") && a.accepting(s) && !b.accepting(s));
    test::check(!a.accepting({}) && !a.accepts(""));
    auto n = Dfa::compile(R"({"type":"null"})");
    test::document(n, "\tnull", true);
    test::document(n, "false", false);
    test::document(n, "nullx", false);

    std::string names = R"({"type":"object","additionalProperties":false,"required":[)";
    std::string doc = "{", props = R"(],"properties":{)";
    for (unsigned i = 0; i < serve_json::max_properties; ++i) {
        auto key = (i ? ",\"" : "\"") + std::to_string(i) + "\"";
        names += key;
        doc += key + ":null";
        props += key + ":true";
    }
    auto many = Dfa::compile(names + props + "}}");
    test::document(many, doc + "}", true);
    test::document(many, "{}", false);
    test::throws<serve_json::SchemaError>([&] { Dfa::compile(names + ",\"overflow\"]}"); });
    return 0;
}
