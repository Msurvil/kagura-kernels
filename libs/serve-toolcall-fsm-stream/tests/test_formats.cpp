#include "support.hpp"

int main() {
    const auto fenced = R"(lead```json
[ {"name":"one","arguments":{"n":1}}, {"name":"two","arguments":{"s":"```"}} ]
```mid<tool_call>
```json
{"name":"three"}
```
</tool_call>```tool_call
{"name":"four","arguments":[]}```tail)";
    const test::Trace sequence{
        test::text("lead"), test::start(1, "one"), test::args(1, R"({"n":1})"), test::end(1),
        test::start(2, "two"), test::args(2, R"({"s":"```"})"), test::end(2), test::text("mid"),
        test::start(3, "three"), test::args(3, "{}"), test::end(3),
        test::start(4, "four"), test::args(4, "[]"), test::end(4), test::text("tail")
    };
    const auto tagged = R"(<tool_call>
<function=read>
<parameter=path>a\b "c"
é <foo></paramX</parameter>
<parameter name="count">42</parameter>
<parameter=empty></parameter>
</function>
</tool_call>!<tool_call name="store"><parameter=k"y>☀</parameter></tool_call>)";
    const test::Trace parameters{
        test::start(1, "read"),
        test::args(1, R"({"path":"a\\b \"c\"\u000aé <foo></paramX","count":"42","empty":""})"),
        test::end(1), test::text("!"), test::start(2, "store"),
        test::args(2, R"({"k\"y":"☀"})"), test::end(2)
    };
    for (const auto width : {1u, 3u, 7u, 4096u}) {
        test::expect(test::parse(fenced, width), sequence);
        test::expect(test::parse(tagged, width), parameters);
        test::expect(test::parse(R"(<tool_call name="empty"></tool_call>)", width),
                     {test::start(1, "empty"), test::args(1, "{}"), test::end(1)});
        test::expect(test::parse("a````json\r\n[]\r\n```b", width), {test::text("a`b")});
    }
    return 0;
}
