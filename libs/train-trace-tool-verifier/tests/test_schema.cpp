#include "test.hpp"

#include <string>

using namespace test;

int main() {
    const Field fields[]{
        {"name", Type::string}, {"size", Type::integer}, {"on", Type::boolean},
        {"tags", Type::array}, {"config", Type::object, false}
    };
    const ToolSchema schemas[]{{"other", {}}, {"lookup", fields, false}};
    const Options strict{schemas, true};
    const std::string_view good[]{
        R"({"tags":[1,{}],"on":false,"name":"test","size":0})",
        R"({"name":"","on":true,"size":-12,"tags":[],"config":{"opt":null}})",
        R"({"n\u0061me":"x","on":true,"size":1,"tags":[]})"
    };
    for (auto json : good) CHECK(arguments(json, strict).verdict == Verdict::accepted);

    const std::string_view mismatched[]{
        "{}",
        R"({"name":"a","size":3,"on":false})",
        R"({"name":"a","size":3,"on":false,"tags":{},"config":{}})",
        R"({"name":null,"size":3,"on":false,"tags":[]})",
        R"({"name":"a","size":"3","on":false,"tags":[]})",
        R"({"name":"a","size":3,"on":1,"tags":[]})",
        R"({"name":"a","size":3,"on":true,"tags":[],"config":null})",
        R"({"name":"a","size":3,"on":true,"tags":[],"extra":true})",
        R"({"name":"x","name":"y","on":false,"tags":[]})",
        R"({"name":"a","size":3,"on":true,"tags":[],"config":[]})"
    };
    Diagnostic diagnostics[1];
    for (auto json : mismatched) {
        const auto report = arguments(json, strict, diagnostics);
        CHECK(report.verdict == Verdict::rejected);
        CHECK(report.issues[Code::SCHEMA_MISMATCH] == 1 && report.issue_count == 1);
        CHECK(diagnostics[0].byte < json.size());
    }
    const auto malformed = R"({"extra":false,"on":bad})";
    CHECK(arguments(malformed, strict).issues[Code::INVALID_JSON_ARGS] == 1);

    const ToolSchema open[]{{"lookup", fields}};
    CHECK(arguments(mismatched[7], {open}).verdict == Verdict::accepted);
    CHECK(arguments("{}", {{}, true}).issues[Code::SCHEMA_MISMATCH] == 1);
    const Step other[]{user(0), Step::call(1, 1, "x", "other", "{}"), result(2, "x"), answer(3)};
    CHECK(verify(other, strict).verdict == Verdict::accepted);

    const Field integers[]{{"n", Type::integer}};
    const ToolSchema numeric[]{{"lookup", integers}};
    for (auto n : {"0", "-0", "-9223372036854775808", "9223372036854775807"}) {
        const auto json = std::string("{\"n\":") + n + "}";
        CHECK(arguments(json, {numeric}).verdict == Verdict::accepted);
    }
    for (auto n : {"9223372036854775808", "-9223372036854775809", "1e0", "2.0", "true"}) {
        const auto json = std::string("{\"n\":") + n + "}";
        CHECK(arguments(json, {numeric}).issues[Code::SCHEMA_MISMATCH] == 1);
    }

    const Field unicode[]{{"\xf0\x9d\x84\x9e", Type::integer}, {"\t", Type::string},
                          {"\\", Type::boolean}, {"", Type::object}};
    const ToolSchema escaped[]{{"lookup", unicode, false}};
    const auto json = R"({"\uD834\uDD1E":1,"\t":"x","\\":true,"":{}})";
    CHECK(arguments(json, {escaped}).verdict == Verdict::accepted);
}
