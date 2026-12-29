// SPDX-License-Identifier: MIT
#include "sse_framer/sse_framer.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>

namespace {

using namespace sse;
using namespace std::literals;

constexpr auto tokens = std::array{
    "The"sv, " next"sv, " step"sv, " is"sv, " to"sv, " parse"sv, " the"sv, " stream"sv,
    "."sv, "\n\n"sv, "Here"sv, "'s"sv, " an"sv, " example"sv, ":\n"sv, "  "sv,
    "value"sv, " ="sv, " \""sv, "hello"sv, " 世界"sv, " 🌊"sv, "\";"sv, "\n"sv,
    "return"sv, " data"sv, "["sv, "i"sv, "]"sv, ";"sv, "\n"sv, "\\"sv
};
constexpr ChunkInfo info{"chatcmpl-example123456789", 1740000000, "example-chat-model"};
constexpr std::size_t chunks = 128;
constexpr std::size_t streams = 2000;

// Four reasoning deltas, 117 text deltas, a tool call in four pieces,
// the finish reason, usage, and [DONE]. HTTP termination is included in bytes.
std::size_t encode_stream(std::span<char> out, Framing mode) {
    const SseChunkWriter writer(mode);
    const auto capacity = out.size();
    auto emit = [&](WriteResult result) {
        if (!result) std::abort();
        out = out.subspan(result.written);
    };
    for (std::size_t i = 0; i < 4; ++i) emit(writer.reasoning(out, info, tokens[i]));
    for (std::size_t i = 4; i < chunks - 7; ++i) {
        emit(writer.content(out, info, tokens[i % tokens.size()]));
    }
    emit(writer.tool_call(out, info, {0, "", "call_example", "lookup"}));
    emit(writer.tool_call(out, info, {0, "{\"query\":"}));
    emit(writer.tool_call(out, info, {0, "\"example\""}));
    emit(writer.tool_call(out, info, {0, "}"}));
    emit(writer.finish(out, info, "tool_calls"));
    emit(writer.usage(out, info, {742, 125}));
    emit(writer.done(out));
    if (mode == Framing::http_chunked) {
        if (out.size() < writer.http_end.size()) std::abort();
        std::copy(writer.http_end.begin(), writer.http_end.end(), out.begin());
        out = out.subspan(writer.http_end.size());
    }
    return capacity - out.size();
}

template<class Operation>
void measure(const char* name, std::size_t bytes, Operation operation) {
    using Clock = std::chrono::steady_clock;
    std::array<double, 5> samples{};
    std::uint64_t checksum = 0;
    for (int i = 0; i < 32; ++i) checksum += operation();
    for (auto& ns : samples) {
        const auto start = Clock::now();
        for (std::size_t i = 0; i < streams; ++i) checksum += operation();
        const auto elapsed = Clock::now() - start;
        ns = std::chrono::duration<double, std::nano>(elapsed).count() / (streams * chunks);
    }
    std::sort(samples.begin(), samples.end());
    const double ns = samples[samples.size() / 2];
    if (checksum == 0) std::abort();
    std::printf("%-22s %8.2f M chunks/s  %6.2f GB/s  %7.2f ns/chunk\n",
                name, 1000.0 / ns, static_cast<double>(bytes) / chunks / ns, ns);
}

void benchmark(Framing mode) {
    std::array<char, chunks * 512> wire{};
    const auto bytes = encode_stream(wire, mode);
    std::printf("%s (%zu bytes, %zu events)\n",
                mode == Framing::sse ? "SSE" : "HTTP chunked + SSE", bytes, chunks);
    measure("encode", bytes, [&] { return encode_stream(wire, mode); });

    std::array<char, 4096> scratch{};
    SseStreamParser parser(scratch, mode);
    auto parse = [&](std::size_t fragment) {
        parser.reset();
        std::size_t count = 0;
        std::size_t payload = 0;
        auto rest = std::string_view(wire.data(), bytes);
        while (!rest.empty()) {
            const auto part = rest.substr(0, fragment);
            const auto result = parser.feed(part, [&](SseEvent event) {
                ++count;
                payload += event.data.size();
            });
            if (!result || result.consumed != part.size()) std::abort();
            rest.remove_prefix(part.size());
        }
        if (parser.finish() != ParseError::none || count != chunks) std::abort();
        return payload;
    };
    measure("parse (whole stream)", bytes, [&] { return parse(bytes); });
    measure("parse (64-byte reads)", bytes, [&] { return parse(64); });
}

} // namespace

int main() {
    benchmark(sse::Framing::sse);
    benchmark(sse::Framing::http_chunked);
}
