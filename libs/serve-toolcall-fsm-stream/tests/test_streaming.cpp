#include "support.hpp"

int main() {
    test::Recorder sink;
    toolcall::Parser parser(sink);
    parser.feed("");
    parser.feed("Hi!<to");
    test::expect(sink.rows, {test::text("Hi!")});
    test::require(parser.pending_prefix_bytes() == 3, "ambiguous prefix");
    parser.feed("p><th");
    test::expect(sink.rows, {test::text("Hi!<top>")});
    parser.feed("ink>1 < 2 <tool_call>literal</tool_call></th");
    test::expect(sink.rows, {test::text("Hi!<top>"), test::thought("1 < 2 <tool_call>literal</tool_call>")});
    parser.feed("ink>ok<tool_");
    parser.feed(R"(call>{"name":"weather")");
    test::expect(sink.rows, {test::text("Hi!<top>"), test::thought("1 < 2 <tool_call>literal</tool_call>"),
                             test::text("ok"), test::start(1, "weather")});
    parser.feed(R"(,"arguments":{"city":"Rom)");
    test::require(sink.rows.back() == test::args(1, R"({"city":"Rom)"), "argument must be live");
    parser.feed(R"(e"}}</tool_c)");
    test::require(sink.rows.back() == test::args(1, R"({"city":"Rome"})"), "premature call end");
    parser.feed("all><tool_call>{\"name\":\"ping\"}</tool_call>Done<");
    parser.finish();
    test::expect(sink.rows, {
        test::text("Hi!<top>"), test::thought("1 < 2 <tool_call>literal</tool_call>"),
        test::text("ok"), test::start(1, "weather"), test::args(1, R"({"city":"Rome"})"),
        test::end(1), test::start(2, "ping"), test::args(2, "{}"), test::end(2), test::text("Done<")
    });

    const std::string binary("a\0b", 3);
    const auto input = binary + "🌕<<reasoning>é</reasoning>x<analysis>中</analysis><to";
    test::expect(test::parse(input, 1), {
        test::text(binary + "🌕<"), test::thought("é"), test::text("x"), test::thought("中"), test::text("<to")
    });
    const auto plain = "a```js<tool_calX<tool_c<tool_callx<thi<````jso";
    test::expect(test::parse(plain, 1), {test::text(plain)});
    const auto labels = "Plain ```json5\n{}\n``` and ```tool_calls\n```json";
    test::expect(test::parse(labels, 1), {test::text(labels)});
    return 0;
}
