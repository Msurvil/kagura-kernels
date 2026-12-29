#include "test.hpp"

#include <string>

using namespace test;
using namespace std::literals;

int main() {
    const std::string_view valid[]{
        "{}", " \n\t{ \"\": [ ] , \"n\": -0.01E+9 } \r",
        R"({"nested":[null,true,false,{},["str",0,-3.0,1e-8]]})",
        R"({"special":"\"\\\/\b\f\n\r\t\u0000\uD834\uDD1E"})",
        "{\"s\":\"\xc2\x80\xe0\xa0\x80\xef\xbf\xbf\xf4\x8f\xbf\xbf\"}",
        R"({"n":123456789012345678901234567890,"big":1E9999})"
    };
    for (auto json : valid) CHECK(arguments(json).verdict == Verdict::accepted);

    const std::string_view broken[]{
        "", " ", "\v{}", "\f{}", "{} x", "{}{}", "{'a':1}", "{", "}", "{a:2}",
        R"({"x":})", R"({"x",1})", R"({"a":1,})", R"({"x":[,]})",
        R"({"x":[true,]})", R"({"n":[false null]})", R"({"a":{]})",
        R"({"x":tru})", R"({"x":False})", R"({"x":nullx})",
        R"({"x":+1})", R"({"x":-.1})", R"({"x":0.})", R"({"x":01})",
        R"({"x":-00})", R"({"x":1e})", R"({"x":2E-})", R"({"x":1e++2})",
        R"({"x":NaN})", R"({"x":Infinity})", R"({"x":"\y"})", R"({"a":"\u01z0"})",
        R"({"k":"\uD800"})", R"({"k":"\udc00"})", R"({"k":"\ud800\u1234"})",
        "{\"k\":\"\n\"}", "{\"k\":\"\t\"}", "{\"k\":\"\0\"}"sv, "{}\0"sv,
        "{\"\xc0\x80\":1}", "{\"s\":\"\xed\xa0\x80\"}", "{\"s\":\"\xe0\x80\x80\"}",
        "{\"s\":\"\xf0\x8f\xbf\xbf\"}", "{\"s\":\"\xf4\x90\x80\x80\"}",
        "{\"s\":\"\xff\"}", "{\"s\":\"\x80\"}", "{\"s\":\"\xc2\"}",
        "{\"s\":\"\xe2\x82", "{\"s\":\"\\", "{\"s\":\"\\u12", "/* comment */ {}"
    };
    Diagnostic sample[1];
    for (auto json : broken) {
        auto report = arguments(json, {}, sample);
        CHECK(report.verdict == Verdict::rejected);
        CHECK(report.issues[Code::INVALID_JSON_ARGS] == 1);
        CHECK(report.issue_count == 1 && report.written == 1);
        CHECK(sample[0].step == 1 && sample[0].byte <= json.size());
    }

    // Every proper prefix ends before the closing brace, including escape fragments.
    constexpr auto complete = R"({"a":{"b":[true,-2.3e-4,"x\uD800\uDC00"]}})"sv;
    for (std::size_t length = 0; length < complete.size(); ++length)
        CHECK(arguments(complete.substr(0, length)).issues[Code::INVALID_JSON_ARGS] == 1);

    for (auto json : {"true", "false", "null", "0", "12e3", "[]", "\"s\""}) {
        const auto report = arguments(json);
        CHECK(report.issues[Code::SCHEMA_MISMATCH] == 1);
        CHECK(report.issues[Code::INVALID_JSON_ARGS] == 0);
    }

    const std::string_view duplicate[]{
        R"({"a":1,"a":2})", R"({"\u0061":1,"a":2})",
        R"({"a":1,"\u0061":2})", R"({"\u0000":1,"\u0000":true})"
    };
    for (auto json : duplicate) CHECK(arguments(json).issues[Code::SCHEMA_MISMATCH] == 1);
}
