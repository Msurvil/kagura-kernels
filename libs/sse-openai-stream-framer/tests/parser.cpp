// SPDX-License-Identifier: MIT
#include "support.hpp"

#include <algorithm>

using namespace sse;
using namespace test;
using namespace std::literals;

namespace {

void check_stream(std::string_view wire, Framing mode, const std::vector<Event>& expected,
                  std::size_t frame_cap = 512, std::size_t line_cap = 256) {
    // Check every possible single split. Destroy the first slice before the
    // second call, including when the first slice ended mid-field or mid-CRLF.
    for (std::size_t i = 0; i <= wire.size(); ++i) {
        std::vector<char> scratch(frame_cap);
        SseStreamParser parser(scratch, mode, line_cap);
        Capture capture;
        std::string first(wire.substr(0, i));
        const auto a = parser.feed(first, capture);
        CHECK(a && a.consumed == i);
        std::fill(first.begin(), first.end(), '!');
        const auto b = parser.feed(wire.substr(i), capture);
        CHECK(b && b.consumed == wire.size() - i);
        CHECK(parser.finish() == ParseError::none);
        CHECK(parser.http_complete() == (mode == Framing::http_chunked));
        CHECK(capture.events == expected);
    }
}

void fields() {
    const std::string_view text =
        "\xef\xbb\xbf: keepalive\r\nid: 1\nretry: 2000\n\n"
        "event: ignored\n\nevent: old\r\ndata: first\r\nevent: new\n"
        "data:  second:field\n: comment\ndata\ndata: last\r\n\r\n"
        "event:\ndata:\n\ndata: [DONE] \n\ndata:[DONE]\n\ndata:\tmore\n\n";
    check_stream(text, Framing::sse,
                 {{"new", "first\n second:field\n\nlast", false},
                  {"message", "", false}, {"message", "[DONE] ", false},
                  {"message", "[DONE]", true}, {"message", "\tmore", false}}, 128);
    check_stream("data:a\0b\n\n"sv, Framing::sse, {{"message", "a\0b"s, false}});
    check_stream("data:hi\r\n\r\n", Framing::sse, {{"message", "hi", false}}, 11, 7);
    check_stream("data\n\n", Framing::sse, {{"message", "", false}}, 6, 4);
    check_stream("\n\r\n", Framing::sse, {}, 2, 0);

    constexpr auto direct = "event: json\ndata: {\"ok\":true}\n\n"sv;
    std::array<char, direct.size()> scratch{};
    SseStreamParser parser(scratch);
    int count = 0;
    CHECK(parser.feed(direct, [&](SseEvent event) {
        CHECK(event.event.data() == direct.substr("event: "sv.size()).data());
        CHECK(event.data.data() == direct.substr("event: json\ndata: "sv.size()).data());
        ++count;
    }));
    CHECK(count == 1);
}

void http() {
    const auto extended = "00A \t; kind = chat;flag ;meta=\"a;\\\"b\";k=v\r\ndata: Hi\n\n\r\n"
                          "0;ok\r\nX-Count: 1\r\nOther:\r\n\r\n"sv;
    check_stream(extended, Framing::http_chunked, {{"message", "Hi", false}});
    check_stream("0\r\n\r\n", Framing::http_chunked, {}, 0, 1);

    std::array<char, 64> scratch{};
    SseStreamParser parser(scratch, Framing::http_chunked);
    Capture capture;
    const auto result = parser.feed(std::string(extended) + "NEXT", capture);
    CHECK(result && parser.http_complete() && result.consumed == extended.size());
    CHECK(capture.events.size() == 1);
    CHECK(parser.feed("NEXT", capture).consumed == 0);
    parser.reset();
    CHECK(!parser.http_complete());
    CHECK(parser.feed(extended, capture));
    CHECK(parser.finish() == ParseError::none && capture.events.size() == 2);
}

void reject(std::string_view input, ParseError error, Framing mode = Framing::http_chunked,
            std::size_t frame_cap = 64, std::size_t line_cap = 32) {
    for (const auto step : {std::size_t{1}, input.size()}) {
        std::vector<char> scratch(frame_cap);
        SseStreamParser parser(scratch, mode, line_cap);
        Capture capture;
        for (std::size_t i = 0; i < input.size(); i += step) {
            const auto result = parser.feed(input.substr(i, step), capture);
            if (!result) break;
        }
        CHECK(parser.finish() == error);
        CHECK(capture.events.empty());
        const auto sticky = parser.feed("data: x\n\n", capture);
        CHECK(sticky.error == error && sticky.consumed == 0);
        parser.reset();
        CHECK(parser.feed(mode == Framing::sse ? "" : "0\r\n\r\n", capture));
        CHECK(parser.finish() == ParseError::none);
    }
}

void errors() {
    for (auto bad : {"\r\n", "G\r\n", "+1\r\n", "-2\r\n", "0x1\r\n", " 1\r\n", "a\n", "12z\r\n"}) {
        reject(bad, ParseError::invalid_chunk_size);
    }
    reject(std::string(2 * sizeof(std::size_t) + 1, 'f'), ParseError::chunk_size_overflow);
    reject("00000", ParseError::line_too_long, Framing::http_chunked, 64, 4);
    for (auto bad : {"1;\r\n", "1;x=\r\n", "1;x=\"\r\n", "1;=v\r\n", "2;k=\"a\"b\r\n"}) {
        reject(bad, ParseError::invalid_chunk_extension);
    }
    for (auto bad : {"1\rx", "1\r\na\n", "1\r\na\rX", "0\r\n\rX"}) {
        reject(bad, ParseError::invalid_chunk_ending);
    }
    for (auto bad : {"0\r\nbad\r\n", "0\r\n:x\r\n", "0\r\n a:b\r\n", "0\r\na:\x01"}) {
        reject(bad, ParseError::invalid_trailer);
    }
    for (auto bad : {"", "1", "2\r\nA", "1\r\nx\r", "0\r\n", "0\r\nX: 1\r\n"}) {
        reject(bad, ParseError::truncated_http);
    }
    reject("1\r\nx\r\n0\r\n\r\n", ParseError::truncated_frame);
    reject("data: x\n", ParseError::truncated_frame, Framing::sse);
    reject("data:\rX\n\n", ParseError::invalid_line_ending, Framing::sse);
    reject("data:hi\r\n\r\n", ParseError::line_too_long, Framing::sse, 64, 6);
    reject("abcdefgh", ParseError::line_too_long, Framing::sse, 64, 7);
    reject("data:hi\r\n\r\n", ParseError::frame_too_large, Framing::sse, 10);
    reject(":\n:\n:\n:\n\n", ParseError::frame_too_large, Framing::sse, 8);
    reject("data:ab\ndata:cd\n\n", ParseError::frame_too_large, Framing::sse, 16);
    reject("\n", ParseError::frame_too_large, Framing::sse, 0);
    reject(chunk("data:") + chunk("ab\n\n"), ParseError::frame_too_large,
           Framing::http_chunked, 8);
}

} // namespace

int main() {
    fields();
    http();
    errors();
}
