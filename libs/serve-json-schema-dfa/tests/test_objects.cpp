#include "check.hpp"

int main() {
    using serve_json::Dfa;
    auto dfa = Dfa::compile(R"({
      "type":"object",
      "properties":{
        "id":{"type":"integer"}, "idea":{"type":"boolean"},
        "meta":{"type":"object","properties":{"ok":{"type":"null"}},
                "required":["ok"],"additionalProperties":false}
      },
      "required":["meta","id"], "additionalProperties":false
    })");
    for (auto v : {
        R"({"id":-10,"meta":{"ok":null}})",
        R"({ "meta" : { "ok" : null }, "idea": true, "\u0069d":1.0 })",
        R"({"idea":false,"id":0,"meta":{"\u006fk":null}})"
    }) test::document(dfa, v, true);
    for (auto v : {
        "{}", R"({"id":1})", R"({"id":1,"meta":{}})",
        R"({"id":1,"meta":{"ok":false}})", R"({"meta":{"ok":null},"id":false})",
        R"({"id":1,"id":1,"meta":{"ok":null}})",
        R"({"id":1,"\u0069d":1,"meta":{"ok":null}})",
        R"({"id":1,"meta":{"ok":null},"more":0})", R"({"id":1,"meta":{"ok":null,}})"
    }) test::document(dfa, v, false);
    auto s = test::prefix(dfa, R"({"id":0,"id)");
    auto bytes = dfa.next_bytes(s);
    test::check(bytes.count() == 2 && bytes['e'] && bytes['\\']);
    test::check(!dfa.advance(s, R"(\u0066)"));
    test::check(dfa.advance(s, R"(ea":true,"meta":{"ok":null})"));
    test::check(!dfa.advance(s, ",") && dfa.advance(s, "}") && dfa.accepting(s));

    auto extra = Dfa::compile(R"({"properties":{"x":{"type":"string"}},
                                 "required":["other"],"additionalProperties":{"type":"number"}})");
    test::document(extra, R"({"other":-3e-7,"x":"","xyz":10})", true);
    test::document(extra, R"({"other":"bad"})", false);
    test::document(extra, R"({"other":2,"x":4})", false);
    test::document(extra, R"({"x":"no other"})", false);
    auto open = Dfa::compile(R"({"type":"object","properties":{"x":false}})");
    test::document(open, R"({"xx":[null,{"x":2}],"":[true]})", true);
    test::document(open, R"({"x":null})", false);
    auto empty = Dfa::compile(R"({"type":"object","additionalProperties":false})");
    test::check(!empty.next_bytes(test::prefix(empty, "{"))['"']);
    test::document(empty, "{ }", true);
    auto odd = Dfa::compile(R"({"required":["","\u0000","a\"b","\ud83d\ude00"]})");
    test::document(odd, R"({"a\u0022b":1,"":2,"\u0000":3,"\ud83d\ude00":4})", true);
    return 0;
}
