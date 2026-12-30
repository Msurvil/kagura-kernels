#include "support.hpp"

int main() {
    const std::string args = R"json({ "msg": "brace } and ] </tool_call> ``` <tool_call> \\" ,
        "s":"escaped: \" \\\" </tool_call> {", "name":"hidden",
        "nested":[{},[],null,true,false,0,-0,23,-4.500e-13,6E+2,"\u005c\t\r\n"] })json";
    const std::string input = R"({"metadata":{"name":"ignore","arguments":[1,"x"]},
        "n\u0061me":"r\u00e9\u4e2d\ud83c\udf15\"\\",
        "arg\u0075ments" :  )" + args + R"( , "extra": [false,"}"]})";
    const std::string name = "ré中🌕\"\\";
    for (auto width : {1u, 2u, 5u, 4096u}) {
        test::expect(test::parse("<tool_call>" + input + "</tool_call>", width),
                     {test::start(1, name), test::args(1, args), test::end(1)});
    }
    for (const std::string value : {"null", "true", "false", "10", "-0.99e+23", "[]",
                                    R"("a\n</tool_call>b")", R"([{},3.0,[-100,1e0]])"}) {
        const auto call = R"(<tool_call>{"name":"f","parameters": )" + value + "  }</tool_call>";
        test::expect(test::parse(call, 1), {test::start(1, "f"), test::args(1, value), test::end(1)});
    }
    const auto escaped = R"(<tool_call>{"name":"a\b\f\n\r\t\/\u0000z"}</tool_call>)";
    test::expect(test::parse(escaped), {
        test::start(1, std::string_view("a\b\f\n\r\t/\0z", 9)), test::args(1, "{}"), test::end(1)
    });
    return 0;
}
