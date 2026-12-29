#include "check.hpp"
#include "train_jsonl/trace.hpp"

#include <sstream>
#include <stdexcept>

using namespace train_jsonl;

int main() {
    std::string log = "\r\n \t \n{\"role\":\"user\",\"content\":\"hi\"}\r\n";
    const auto bad1 = log.size();
    log += "{\"role\":\"assistant\",\"content\":1,}\n";
    const auto bad2 = log.size();
    log += " \t[truX]\n";
    const auto next = log.size();
    log += "  {\"type\":\"tool_output\",\"output\":\"a\\n\xf0\x9f\x98\x83\"} \r\n";
    log += "null\n\n{\"invalid\":\"";
    TraceParser parser;
    const SessionTrace expected = parser.parse(log);
    check(expected.summary() == Summary{3, 1, 0, 0, 1, 3, 5, {}});
    check(expected.records[1].source.begin == next + 2);
    check(expected.records[1].line == 6);
    check(expected.parse_warnings[0] == Warning{4, log.find('}', bad1), JsonError::expected_key});
    check(expected.parse_warnings[1] == Warning{5, bad2 + 6, JsonError::invalid_literal});
    check(expected.parse_warnings[2] == Warning{9, log.size(), JsonError::unexpected_end});

    auto verify = [&](const SessionTrace& actual) {
        check(actual.summary() == expected.summary());
        check(actual.records == expected.records);
        check(actual.events == expected.events);
        check(actual.parse_warnings == expected.parse_warnings);
    };
    for (std::size_t stride = 1; stride <= log.size(); ++stride) {
        parser.reset();
        for (std::size_t pos = 0; pos < log.size(); pos += stride) {
            parser.feed({});
            parser.feed(std::string_view(log).substr(pos, stride));
        }
        verify(parser.finish());
        verify(parser.finish());
    }
    bool refused = false;
    try { parser.feed("[]"); } catch (const std::logic_error&) { refused = true; }
    check(refused);
    std::istringstream in(log);
    verify(parser.read(in));
    std::istringstream throwing(log);
    throwing.exceptions(std::ios::failbit | std::ios::badbit);
    verify(parser.read(throwing));
    std::istringstream broken;
    broken.setstate(std::ios::badbit);
    refused = false;
    try { parser.read(broken); } catch (const std::ios_base::failure&) { refused = true; }
    check(refused);

    check(parser.parse("").summary() == Summary{});
    check(parser.parse("\r\n\t\n \r").summary() == Summary{});
    check(parser.parse("42\ntrue\n[]").records.size() == 3);
    check(parser.trace().parse_warnings.empty());
    parser.reset();
    parser.feed("{}\n[");
    check(parser.trace().records.size() == 1 && parser.trace().parse_warnings.empty());
    parser.feed("0]");
    check(parser.finish().records.size() == 2);
}
