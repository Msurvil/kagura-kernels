#include "support.hpp"

int main() {
    using namespace std::string_view_literals;
    constexpr auto name = "A\"\\N\\G\n\r\t\0\x01\x1f\x7f/<>]"sv;
    constexpr auto unicode = "\xc2\x80\xdf\xbf\xe0\xa0\x80\xed\x9f\xbf"
                             "\xee\x80\x80\xef\xbf\xbf\xf0\x90\x80\x80\xf4\x8f\xbf\xbf"sv;
    const ge::Node nodes[] = {{name, "\"; }\n\\l"}, {unicode, "λ"}};
    const ge::GraphView graph{name, nodes, {}};
    const auto json = test::render(graph, ge::Format::json);
    const auto dot = test::render(graph, ge::Format::dot);
    constexpr auto escaped_json = R"(A\"\\N\\G\n\u000d\u0009\u0000\u0001\u001f\u007f/<>])"sv;
    constexpr auto escaped_dot = R"(A\"\\N\\G\n\\u000d\\u0009\\u0000\\u0001\\u001f\\u007f/<>])"sv;
    // Both the graph and the first node carry the same label.
    test::require(json.find(escaped_json) < json.rfind(escaped_json));
    test::require(dot.find(escaped_dot) < dot.rfind(escaped_dot));
    test::require(json.find(R"("op":"\"; }\n\\l")") != json.npos);
    test::require(dot.find(R"((\"; }\n\\l)\noutput)") != dot.npos);
    for (const auto* text : {&json, &dot}) {
        test::require(text->find(unicode) != text->npos && text->find("λ") != text->npos);
        test::require(text->find_first_of("\0\r\t\x7f"sv) == text->npos);
    }
    return 0;
}
