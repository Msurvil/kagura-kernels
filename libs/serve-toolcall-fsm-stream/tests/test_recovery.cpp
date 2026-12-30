#include "support.hpp"

int main() {
    using Code = toolcall::WarningCode;
    const std::string thought = "<think>abc</thi";
    test::expect(test::parse(thought, 1), {
        test::thought("abc</thi"), test::warning(Code::unexpected_eof, thought.size())
    });
    const std::string unclosed = R"(p<tool_call>{"name":"f","arguments":{"msg":"</tool_call>\)";
    test::expect(test::parse(unclosed, 1), {
        test::text("p"), test::start(1, "f"), test::args(1, R"({"msg":"</tool_call>\)"),
        test::warning(Code::unexpected_eof, unclosed.size()), test::aborted(1)
    });
    const std::string partial = R"(```json {"name":"x"}``)";
    test::expect(test::parse(partial), {test::start(1, "x"), test::args(1, "{}"),
                 test::warning(Code::unexpected_eof, partial.size()), test::aborted(1)});
    const std::string prefix = R"(<tool_call>{"name":"bad","arguments":)";
    const std::string good = R"(<tool_call>{"name":"ok"}</tool_call>after)";
    for (const std::string value : {"00", "2.", "1e+", "-x", "1e", "tru", "nan", "{}[]",
                                     "[1,]", R"({"a":})", R"({"a" 0})", "[}", R"("\q")",
                                     R"("\ud800")", R"("\udc00")", R"("\u000x")", "\"\n\"",
                                     R"(1, "name":"again")", R"(0, "parameters":{})"}) {
        const auto input = prefix + value + "}</tool_call>before" + good;
        auto actual = test::parse(input, 1);
        test::expect(test::parse(input), actual);
        const auto warn = std::find_if(actual.begin(), actual.end(), [](const test::Row& r) {
            return r.kind == test::Kind::warning;
        });
        test::require(warn != actual.end() && warn->offset < input.find("before"), value);
        test::require(actual.front() == test::start(1, "bad"), value);
        test::expect(test::Trace(warn + 1, actual.end()), {
            test::aborted(1), test::text("before"), test::start(2, "ok"), test::args(2, "{}"),
            test::end(2), test::text("after")
        });
    }
    const std::string missing = R"(<tool_call>{"arguments":)";
    test::expect(test::parse(missing + R"({"a":"</tool_call>"},"name":"late"}</tool_call>tail)"), {
        test::warning(Code::missing_name, missing.size()), test::text("tail")
    });
    const std::string broken = "<tool_call>{!";
    test::expect(test::parse(broken + good, 3), {
        test::warning(Code::invalid_syntax, broken.size() - 1),
        test::start(1, "ok"), test::args(1, "{}"), test::end(1), test::text("after")
    });
    const std::string fence = R"(```json {"name":"recovered"}```)";
    test::expect(test::parse(broken + fence, 1), {
        test::warning(Code::invalid_syntax, broken.size() - 1),
        test::start(1, "recovered"), test::args(1, "{}"), test::end(1)
    });
    test::expect(test::parse(prefix + fence), {
        test::start(1, "bad"), test::warning(Code::invalid_syntax, prefix.size() + 7),
        test::aborted(1), test::start(2, "recovered"), test::args(2, "{}"), test::end(2)
    });
    const std::string early = R"(<tool_call>{"name":"f","arguments":[1</tool_call>)";
    test::expect(test::parse(early + "tail"), {
        test::start(1, "f"), test::args(1, "[1"), test::warning(Code::invalid_syntax, early.size() - 1),
        test::aborted(1), test::text("tail")
    });
    return 0;
}
