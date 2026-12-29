// SPDX-License-Identifier: MIT
#include "support.hpp"

#include <algorithm>
#include <random>

using namespace sse;
using namespace test;

namespace {

void exercise(std::string_view wire, Framing mode, const std::vector<Event>& expected) {
    std::mt19937 rng(1001);
    for (const auto step : std::array<std::size_t, 4>{1, 3, 0, wire.size()}) {
        std::array<char, 4096> scratch{};
        SseStreamParser parser(scratch, mode);
        Capture capture;
        auto rest = wire;
        std::string packet;
        while (!rest.empty()) {
            const auto n = (std::min)(rest.size(), step ? step : 1 + rng() % 127);
            packet.assign(rest.substr(0, n));
            const auto result = parser.feed(packet, capture);
            CHECK(result && result.consumed == n);
            std::fill(packet.begin(), packet.end(), '?');
            rest.remove_prefix(n);
        }
        CHECK(parser.finish() == ParseError::none);
        CHECK(capture.events == expected);
    }
}

void roundtrip() {
    const SseChunkWriter plain;
    const SseChunkWriter framed(Framing::http_chunked);
    std::string raw;
    std::string wire;
    std::vector<Event> expected;
    auto add = [&](auto encode) {
        std::array<char, 4096> buf{};
        const auto a = encode(plain, buf);
        CHECK(a);
        auto payload = std::string_view(buf.data(), a.written);
        CHECK(payload.starts_with("data: ") && payload.ends_with("\n\n"));
        raw += payload;
        const auto data = payload.substr(6, payload.size() - 8);
        expected.push_back({"message", std::string(data), data == "[DONE]"});
        const auto b = encode(framed, buf);
        CHECK(b);
        wire.append(buf.data(), b.written);
    };
    add([](auto w, auto& out) { return w.reasoning(out, info, "检查…"); });
    add([](auto w, auto& out) { return w.content(out, info, "Hi 🌍 \"hello\"\r\n"); });
    const std::string long_text(1500, 'v');
    add([&](auto w, auto& out) { return w.content(out, info, long_text); });
    add([](auto w, auto& out) { return w.tool_call(out, info, {0, "{\"x\":", "call1", "f"}); });
    add([](auto w, auto& out) { return w.tool_call(out, info, {0, "1}"}); });
    add([](auto w, auto& out) { return w.finish(out, info, "stop"); });
    add([](auto w, auto& out) { return w.usage(out, info, {73, 123}); });
    add([](auto w, auto& out) { return w.done(out); });
    wire += SseChunkWriter::http_end;

    exercise(raw, Framing::sse, expected);
    exercise(wire, Framing::http_chunked, expected);
    exercise(chunk(raw) + std::string(SseChunkWriter::http_end), Framing::http_chunked, expected);

    // Put every CR, LF, field-name byte and UTF-8 byte in its own HTTP chunk.
    std::string tiny;
    for (char c : raw) {
        if (c == '\n') tiny += chunk("\r");
        tiny += chunk({&c, 1});
    }
    tiny += SseChunkWriter::http_end;
    exercise(tiny, Framing::http_chunked, expected);
}

} // namespace

int main() {
    roundtrip();
}
