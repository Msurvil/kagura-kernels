#include "support.hpp"

int main() {
    using Parser = toolcall::Parser;
    using Code = toolcall::WarningCode;
    const std::string limit(Parser::max_name_bytes, 'a');
    const std::string prefix = R"(<tool_call>{"name":")";
    const std::string suffix = R"("}</tool_call>)";
    test::expect(test::parse(prefix + limit + suffix, 1),
                 {test::start(1, limit), test::args(1, "{}"), test::end(1)});
    test::expect(test::parse(prefix + limit + "b" + suffix + "ok", 1),
                 {test::warning(Code::name_too_long, prefix.size() + limit.size()), test::text("ok")});
    const std::string named = "<tool_call><function=";
    test::expect(test::parse(named + limit + "b></function></tool_call>ok"),
                 {test::warning(Code::name_too_long, named.size() + limit.size()), test::text("ok")});
    const std::string attribute = "<tool_call name=\"";
    test::expect(test::parse(attribute + limit + "b\"></tool_call>ok", 1),
                 {test::warning(Code::name_too_long, attribute.size() + limit.size()), test::text("ok")});

    const auto nested = [](std::size_t depth) {
        return std::string(depth, '[') + "1" + std::string(depth, ']');
    };
    const std::string begin = R"(<tool_call>{"name":"f","arguments":)";
    const std::string end = "}</tool_call>ok";
    const auto deepest = nested(Parser::max_json_depth - 1);
    test::expect(test::parse(begin + deepest + end, 1),
                 {test::start(1, "f"), test::args(1, deepest), test::end(1), test::text("ok")});
    test::expect(test::parse(begin + nested(Parser::max_json_depth) + end, 1), {
        test::start(1, "f"), test::args(1, std::string(Parser::max_json_depth, '[')),
        test::warning(Code::nesting_limit, begin.size() + Parser::max_json_depth - 1),
        test::aborted(1), test::text("ok")
    });

    const std::string unknown(65536, 'x');
    test::expect(test::parse("<tool_call>{\"" + unknown + "\":\"" + unknown +
                             R"(","name":"go"}</tool_call>)", 3),
                 {test::start(1, "go"), test::args(1, "{}"), test::end(1)});

    const std::string sample =
        R"(abc<<think>☀</think><tool_call>{"name":"n","arguments":{"x":"\"<tag>"}}</tool_call>)"
        R"(```json[{"name":"b"}]```<tool_call name="c"><parameter=k>v</parameter></tool_call><to)";
    const auto reference = test::parse(sample);
    for (std::size_t i = 0; i <= sample.size(); ++i) {
        test::Recorder sink;
        Parser parser(sink);
        parser.feed(std::string_view(sample).substr(0, i));
        parser.feed(std::string_view(sample).substr(i));
        parser.finish();
        test::expect(sink.rows, reference);
        // A turn may end at any offset, including inside a delimiter or UTF-8 character.
        const auto tail = std::string_view(sample).substr(0, i);
        test::expect(test::parse(tail), test::parse(tail, 1));
    }
    return 0;
}
