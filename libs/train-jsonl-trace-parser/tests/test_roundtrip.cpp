#include "check.hpp"
#include "train_jsonl/trace.hpp"

#include <sstream>

using namespace train_jsonl;

int main() {
    const std::string input =
        " \r\n\t" R"({ "session_id" : "a b", "role": "user", "content" : "x \\ \"\t []\u263a", "extra": [ -0.10E+03 , null , {} ] })" "\r\n"
        R"({ "type":"tool_call","arguments":{ "n":99999999999999999999, "n":-0,"path":"a\\b" }, "unknown":true })" "\n"
        R"({"type": "tool_result", "output": "aaa \" } \\ "})" "\n"
        R"([ 1, 2, { "x" : false } ])" "\n"
        "  \"a b\"  \n 42 \n  true\r\nnull";
    const std::string canonical =
        R"({"session_id":"a b","role":"user","content":"x \\ \"\t []\u263a","extra":[-0.10E+03,null,{}]})" "\n"
        R"({"type":"tool_call","arguments":{"n":99999999999999999999,"n":-0,"path":"a\\b"},"unknown":true})" "\n"
        R"({"type":"tool_result","output":"aaa \" } \\ "})" "\n"
        "[1,2,{\"x\":false}]\n\"a b\"\n42\ntrue\nnull\n";

    std::ostringstream streamed, replayed, twice;
    TraceParser writer(&streamed);
    for (char c : input) writer.feed(std::string_view(&c, 1));
    const auto& trace = writer.finish();
    trace.write_jsonl(replayed, input);
    check(trace.records.size() == 8 && trace.parse_warnings.empty());
    check(streamed.str() == canonical);
    check(replayed.str() == canonical);
    TraceParser reader(&twice);
    const auto& round_trip = reader.parse(canonical);
    check(twice.str() == canonical);
    check(round_trip.summary() == trace.summary());
    check(round_trip.session_id == trace.session_id);
    check(round_trip.events.size() == trace.events.size());
    for (std::size_t i = 0; i < trace.events.size(); ++i) {
        check(round_trip.events[i].kind == trace.events[i].kind);
        check(round_trip.events[i].chars == trace.events[i].chars);
    }
    std::ostringstream recovered;
    TraceParser repair(&recovered);
    const auto& valid = repair.parse("[1]\n{\n[2]\n\ntr");
    check(valid.parse_warnings.size() == 2 && recovered.str() == "[1]\n[2]\n");
    std::ostringstream failed;
    failed.setstate(std::ios::badbit);
    bool threw = false;
    try { valid.write_jsonl(failed, "[1]\n{\n[2]\n\ntr"); }
    catch (const std::ios_base::failure&) { threw = true; }
    check(threw);
}
