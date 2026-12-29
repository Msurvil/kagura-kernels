#include "check.hpp"
#include "train_jsonl/trace.hpp"

#include <limits>

using namespace train_jsonl;

int main() {
    const std::string_view log = R"({"session_id":"task\u002d1","role":"user","content":"Hi\u0021"}
{"role":"assistant","reasoning_content":"plan","content":null,"tool_calls":[{"id":"A","type":"function","function":{"name":"edit","arguments":"{\"x\":1}"}}],"usage":{"prompt_tokens":20,"completion_tokens":6}}
{"role":"tool","tool_call_id":"A","content":"OK"}
{"type":"assistant","message":{"role":"assistant","content":[{"type":"thinking","thinking":"hmm"},{"type":"tool_use","id":"B","name":"run","input":{"cmd":"ls","n":42}},{"type":"text","text":"done"}],"usage":{"input_tokens":12,"output_tokens":3,"total_tokens":16}}}
{"type":"user","message":{"content":[{"type":"tool_result","tool_use_id":"B","content":[{"type":"text","text":"abc"}]}]}}
{"type":"unknown","extra":"retained"}
)";
    TraceParser parser;
    const auto& trace = parser.parse(log);
    check(trace.session_id == "task-1");
    check(trace.summary() == Summary{6, 4, 2, 2, 2, 0, 28, {32, 9, 42}});
    check(trace.events.size() == 10);
    check(trace.usage_events.size() == 2);
    check(trace.usage_events[0].line == 2 && !trace.usage_events[0].cumulative);
    check(trace.usage_events[0].tokens == TokenUsage{20, 6, 26});
    check(trace.usage_events[0].source.view(log) == R"({"prompt_tokens":20,"completion_tokens":6})");
    const auto& user = trace.events[trace.turns[0]];
    check(user.kind == EventKind::user && user.chars == 3);
    check(user.line == 1 && user.source == trace.records[0].source);
    check(user.content.view(log) == R"("Hi\u0021")");
    check(user.content.view(log).data() == log.data() + log.find("\"Hi"));
    check(trace.events[trace.turns[1]].content.view(log) == "null");
    const auto& first = trace.events[trace.tool_calls[0]];
    check(first.call_id.view(log) == "\"A\"" && first.name.view(log) == "\"edit\"");
    check(first.content.view(log) == R"("{\"x\":1}")");
    check(trace.events[trace.tool_results[0]].call_id.view(log) == first.call_id.view(log));
    const auto& second = trace.events[trace.tool_calls[1]];
    check(second.content.view(log) == R"({"cmd":"ls","n":42})");
    check(second.chars == 2 && second.line == 4);
    check(trace.events[trace.reasoning_events[1]].content.view(log) == "\"hmm\"");
    check(trace.events[trace.tool_results[1]].call_id.view(log) == "\"B\"");
    check(trace.events[trace.turns[2]].chars == 4);
    check(trace.events[trace.turns[3]].chars == 0);
    check(trace.turn_text(0).size() == 1 && trace.turn_text(0).front() == user.content);
    check(trace.turn_text(1).empty() && trace.turn_text(3).empty());
    check(trace.turn_text(2).size() == 1 && trace.turn_text(2).front().view(log) == "\"done\"");

    const std::string_view envelopes = R"({"type":"session_meta","payload":{"id":"stream"}}
{"type":"response_item","payload":{"type":"message","role":"user","content":[{"type":"input_text","text":"do"}]}}
{"type":"response_item","payload":{"type":"reasoning","summary":[{"type":"summary_text","text":"why"}]}}
{"type":"response_item","payload":{"type":"function_call","call_id":"c","name":"pwd","arguments":"{}"}}
{"type":"response_item","payload":{"type":"function_call_output","call_id":"c","output":"ok"}}
{"type":"event_msg","payload":{"type":"agent_message","message":"yes"}}
{"type":"event_msg","payload":{"type":"token_count","info":{"last_token_usage":{"input_tokens":5,"output_tokens":1},"total_token_usage":{"total_tokens":100}}}}
{"event":"token_usage","data":{"input_tokens":2,"output_tokens":1}}
)";
    const auto& nested = parser.parse(envelopes);
    check(nested.session_id == "stream");
    check(nested.summary() == Summary{8, 2, 1, 1, 1, 0, 12, {7, 2, 9}});
    check(nested.events[1].content.view(envelopes).front() == '[');
    check(nested.events[4].content.view(envelopes) == "\"yes\"");

    const auto& batch = parser.parse(R"({"sessionId":42,"messages":[{"role":"system","content":"a"},{"r\u006fle":"us\u0065r","content":"b"},{"role":"assistant","content":"c"}]}
[{"type":"reasoning","text":"ok"},{"type":"tool_call","name":"read","args":{"path":"x"}},{"type":"tool_result","result":"ok"}]
{"type":"usage","input_tokens":18446744073709551615,"output_tokens":10}
{"type":"token_usage","input_tokens":1,"output_tokens":-3}
)");
    check(batch.session_id == "42");
    constexpr auto max = std::numeric_limits<std::uint64_t>::max();
    check(batch.summary() == Summary{4, 3, 1, 1, 1, 0, 8, {max, 10, max}});
    check(batch.events[0].kind == EventKind::system);
    check(batch.events[1].kind == EventKind::user);
    check(batch.events[2].kind == EventKind::assistant);
    const auto& optional = parser.parse(R"({"role":"assistant","reasoning_content":null,"tool_calls":[null],"content":"hi"})");
    check(optional.summary() == Summary{1, 1, 0, 0, 0, 0, 2, {}});
    check(optional.usage_events.empty());
}
