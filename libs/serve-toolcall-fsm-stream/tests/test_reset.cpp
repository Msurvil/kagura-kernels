#include "support.hpp"

int main() {
    test::Recorder sink;
    toolcall::Parser parser(sink);
    const std::string next = R"(hi<tool_call>{"name":"go","arguments":[1]}</tool_call>)";
    const auto expected = test::parse(next);
    for (int i = 0; i < 128; ++i) {
        for (const auto tail : {"<thi", "<think>ab", "```json [{", "<tool_call>{!",
                                R"(<tool_call>{"name":"x","arguments":"\uD811\u)",
                                R"(<tool_call><function=x><parameter=p>value</par)"}) {
            parser.reset();
            sink = {};
            parser.feed(tail);
            if (i % 2 == 0) parser.finish();
            parser.reset();
            sink = {};
            test::require(!parser.bytes_consumed() && !parser.pending_prefix_bytes(), "dirty reset");
            parser.feed(next);
            parser.finish();
            parser.finish();
            parser.feed("ignored");
            test::require(parser.bytes_consumed() == next.size(), "feed after finish");
            test::expect(sink.rows, expected);
        }
    }
    return 0;
}
