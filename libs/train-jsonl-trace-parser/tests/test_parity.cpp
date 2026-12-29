#include "check.hpp"
#include "train_jsonl/trace.hpp"

#include <array>
#include <sstream>

using namespace train_jsonl;

int main() {
    // The same conversation in flat, enveloped and block-oriented forms.
    const std::array<std::string_view, 3> inputs{
        R"({"type":"user_prompt","session_id":"s","prompt":"A\ud83d\ude03"}
{"type":"reasoning","text":"why"}
{"type":"tool_call","name":"run","call_id":"1","arguments":{"cmd":"ls"}}
{"type":"tool_output","call_id":"1","output":"ok\n"}
{"type":"assistant","content":"ab","data":{"ignored":true}}
{"type":"usage","prompt_tokens":11,"completion_tokens":4}
)",
        R"({"sessionId":"s","event":"user","data":{"content":"\u0041\ud83d\ude03"}}
{"event":"reasoning","data":{"content":null,"summary":[{"text":"why"}]}}
{"event":"tool_call","tool_call":{"id":"1","type":"function","function":{"name":"run","arguments":{"cmd":"ls"}}}}
{"event":"tool_result","tool_result":{"tool_call_id":"1","content":"ok\u000a"}}
{"role":"assistant","content":[{"type":"text","text":"a"},"b"]}
{"type":"token_count","info":{"total_token_usage":{"input_tokens":11,"output_tokens":4,"total_tokens":15}}}
)",
        "{\"role\":\"user\",\"conversation_id\":\"s\",\"content\":\"A\xf0\x9f\x98\x83\"}\r\n"
        R"({"type":"thinking","thinking":"why"}
{"type":"tool_use","id":"1","name":"run","input":{"cmd":"ls"}}
{"role":"tool","tool_call_id":"1","content":[{"type":"text","text":"ok\n"}]}
{"type":"response_item","payload":{"type":"message","role":"assistant","content":[{"type":"output_text","text":"ab"}]}}
{"usage":{"input_tokens":11,"output_tokens":4}})"
    };
    constexpr std::array kinds{EventKind::user, EventKind::reasoning, EventKind::tool_call,
                               EventKind::tool_result, EventKind::assistant};
    constexpr std::array counts{2U, 3U, 2U, 3U, 2U};
    constexpr Summary expected{6, 2, 1, 1, 1, 0, 12, {11, 4, 15}};
    TraceParser parser;
    JsonParser json;
    std::uint32_t seed = 42;
    for (auto input : inputs) {
        for (int attempt = 0; attempt < 32; ++attempt) {
            parser.reset();
            auto remaining = input;
            while (!remaining.empty()) {
                seed = seed * 1664525U + 1013904223U;
                const auto chunk = remaining.substr(0, 1 + (seed >> 26));
                parser.feed(chunk);
                remaining.remove_prefix(chunk.size());
            }
            const auto& trace = parser.finish();
            check(trace.summary() == expected);
            check(trace.session_id == "s" && trace.events.size() == kinds.size());
            for (std::size_t i = 0; i < kinds.size(); ++i) {
                const auto& event = trace.events[i];
                check(event.kind == kinds[i] && event.chars == counts[i]);
                check(event.line == i + 1);
                check(event.content.begin >= event.source.begin && event.content.end <= event.source.end);
            }
            check(trace.events[2].call_id.view(input) == "\"1\"");
            check(trace.events[2].name.view(input) == "\"run\"");
            check(trace.events[3].call_id.view(input) == "\"1\"");
            std::string joined, text;
            for (const auto range : trace.turn_text(1)) {
                check(json.parse(range.view(input)).decode(text));
                joined += text;
            }
            check(joined == "ab");
            std::ostringstream output;
            trace.write_jsonl(output, input);
            check(parser.parse(output.str()).summary() == expected);
        }
    }
}
