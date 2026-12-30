#include "support.hpp"

#include <iterator>
#include <random>

int main() {
    // Reproducible edits exercise recovery and prefix overlap on hostile boundaries.
    constexpr std::string_view seeds[] = {
        R"(a<think><tool_call></think><tool_call>{"name":"f","arguments":[{"x":"</tool_call>"}]}</tool_call>z)",
        R"(```json [{"name":"a"},{"name":"b","arguments":{"a":-1.2E-3,"b":true}}]```)",
        R"(<tool_call><function=x><parameter=arg>a\"b</parameter></function></tool_call>)",
        R"(<tool_call name="c"><parameter name="k">☀</parameter></tool_call>)",
        R"(<tool_call>```json{"name":"\ud83c\udf15","arguments":"\\\""}```</tool_call>)",
        R"(<<tool_tool_call><anal<analysis>...</analysis>`````json5)"
    };
    constexpr std::string_view inserts[] = {
        "<", ">", "```", "\\", "\"", "}", "[", "\n", ",", "</tool_call>", "<tool_call>",
        "\\uD888", "<parameter=", "```json", "<function=", ":", "null"
    };
    std::mt19937 random(0x78075u);
    for (const auto seed : seeds) {
        for (int trial = 0; trial < 512; ++trial) {
            std::string input(seed);
            const auto edits = 1 + random() % 6;
            for (std::size_t n = 0; n < edits; ++n) {
                const auto pos = random() % (input.size() + 1);
                switch (random() % 4) {
                case 0: input.erase(pos, 1 + random() % 8); break;
                case 1: input.insert(pos, 1, static_cast<char>(random() & 255)); break;
                case 2: input.insert(pos, inserts[random() % std::size(inserts)]); break;
                default: input.resize(pos); break;
                }
            }
            const auto reference = test::parse(input);
            test::expect(test::parse(input, 1), reference);
            test::expect(test::parse(input, 3), reference);
            for (const auto& event : reference)
                test::require(event.offset <= input.size(), "warning beyond EOF");
        }
    }
    return 0;
}
