#include "check.hpp"
#include "train_jsonl/trace.hpp"

#include <sstream>
#include <stdexcept>

using namespace train_jsonl;

int main() {
    // A single argument crosses many read buffers and ends in an escape.
    constexpr std::size_t length = 6 * 1024 * 1024 + 13;
    std::string input = "\n{\"type\":\"tool_result\",\"output\":\"";
    const auto start = input.size() - 1;
    input += std::string(length, 'x');
    input += "\\uD83D\\uDE03\"}\n{\"role\":\"user\",\"content\":\"z\"}";
    TraceParser parser;
    std::istringstream stream(input);
    const auto& trace = parser.read(stream);
    check(trace.summary() == Summary{2, 1, 0, 0, 1, 0, length + 2, {}});
    const auto& result = trace.events[0];
    check(result.content == ByteRange{start, start + length + 14});
    check(result.content.view(input).substr(length + 1) == "\\uD83D\\uDE03\"");
    check(trace.events[1].line == 3);

    for (auto range : {ByteRange{1, 0}, ByteRange{0, input.size() + 1}, ByteRange{1ULL << 40, 1ULL << 41}}) {
        bool threw = false;
        try { range.view(input); } catch (const std::out_of_range&) { threw = true; }
        check(threw);
    }
    check(ByteRange{}.view(input).empty());
    input.resize(start + length);
    input += "\n{}\n";
    check(parser.parse(input).parse_warnings.size() == 1);
    check(parser.trace().events.empty() && parser.trace().records[0].line == 3);

    constexpr std::size_t depth = 100000;
    std::string deep(depth, '[');
    deep += "{\"text\":\"hi\"}";
    deep.append(depth, ']');
    JsonParser json;
    auto value = json.parse(deep);
    check(value && value.string_chars() == 2);
    for (std::size_t level = 0; level < depth; ++level) {
        check(value.kind() == Kind::array && value.offset() == level);
        value = *value.begin();
    }
    check(value.get("text").equals("hi"));
    deep.pop_back();
    check(!json.parse(deep));
    check(json.error().code == JsonError::unexpected_end && json.error().offset == deep.size());
    check(json.parse("[]"));

    // Prefix truncation must never create a partial event.
    const std::string line = R"({"role":"assistant","content":[{"type":"text","text":"hi"},{"type":"tool_use","input":{"a":[1,2,3]}}]})";
    for (std::size_t size = 1; size < line.size(); ++size) {
        const auto& part = parser.parse(std::string_view(line).substr(0, size));
        check(part.parse_warnings.size() == 1);
        check(part.parse_warnings[0].offset == size);
        check(part.events.empty() && part.records.empty());
    }
    check(parser.parse(line).events.size() == 2);
}
