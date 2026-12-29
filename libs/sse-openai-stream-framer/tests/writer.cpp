// SPDX-License-Identifier: MIT
#include "support.hpp"

#include <algorithm>
#include <limits>

using namespace sse;
using namespace test;

namespace {

const std::string header = R"(data: {"id":"chatcmpl-example","object":"chat.completion.chunk","created":1700000000,"model":"example-model",)";
const std::string choice = header + R"("choices":[{"index":0,"delta":{)";
const std::string tail = "},\"finish_reason\":null}]}\n\n";

template<class Encode>
void verify(const std::string& plain, Encode encode) {
    for (auto mode : {Framing::sse, Framing::http_chunked}) {
        const SseChunkWriter writer(mode);
        const std::string wire = mode == Framing::sse ? plain : chunk(plain);
        const auto query = encode(writer, std::span<char>{});
        CHECK(query.error == WriteError::buffer_too_small && query.written == 0);
        CHECK(query.required == wire.size());
        std::vector<char> storage(wire.size() + 3);
        for (std::size_t n = 0; n <= wire.size() + 1; ++n) {
            std::fill(storage.begin(), storage.end(), '#');
            auto out = std::span(storage).subspan(1, n);
            const auto result = encode(writer, out);
            CHECK(result.required == wire.size());
            CHECK(storage.front() == '#');
            const std::string_view guard(storage.data() + 1 + n, storage.size() - 1 - n);
            CHECK(guard.find_first_not_of('#') == std::string_view::npos);
            if (n < wire.size()) {
                CHECK(!result && result.written == 0);
                CHECK(result.error == WriteError::buffer_too_small);
            } else {
                CHECK(result && result.written == wire.size());
                CHECK(std::string_view(out.data(), result.written) == wire);
                CHECK(storage[wire.size() + 1] == '#');
            }
        }
    }
}

void escaping() {
    std::string raw;
    for (int c = 0; c < 32; ++c) raw.push_back(static_cast<char>(c));
    raw += "\"\\/ café 漢字 🌊";
    const std::string escaped =
        R"(\u0000\u0001\u0002\u0003\u0004\u0005\u0006\u0007\b\t\n\u000b\f\r\u000e\u000f)"
        R"(\u0010\u0011\u0012\u0013\u0014\u0015\u0016\u0017\u0018\u0019\u001a\u001b\u001c\u001d\u001e\u001f)"
        R"(\"\\/ café 漢字 🌊)";
    verify(choice + "\"content\":\"" + escaped + "\"" + tail,
           [&](auto w, auto out) { return w.content(out, info, raw); });

    verify(R"(data: {"id":"q\"","object":"chat.completion.chunk","created":18446744073709551615,"model":"a\\b","choices":[{"index":0,"delta":{"content":""},"finish_reason":null}]})" "\n\n",
           [](auto w, auto out) {
               return w.content(out, {"q\"", (std::numeric_limits<std::uint64_t>::max)(), "a\\b"}, {});
           });
}

void variants() {
    verify(choice + R"("reasoning_content":"\nthink")" + tail,
           [](auto w, auto out) { return w.reasoning(out, info, "\nthink"); });
    verify(choice + R"("tool_calls":[{"index":1,"id":"ca\"ll","type":"function","function":{"name":"look\tup","arguments":"{\"x\":"}}])" + tail,
           [](auto w, auto out) {
               return w.tool_call(out, info, {1, "{\"x\":", "ca\"ll", "look\tup"});
           });
    verify(choice + R"("tool_calls":[{"index":1,"function":{"arguments":"42}"}}])" + tail,
           [](auto w, auto out) { return w.tool_call(out, info, {1, "42}"}); });
    verify(choice + "},\"finish_reason\":\"tool_calls\"}]}\n\n",
           [](auto w, auto out) { return w.finish(out, info, "tool_calls"); });
    verify(header + R"("choices":[],"usage":{"prompt_tokens":123,"completion_tokens":45,"total_tokens":168}})" "\n\n",
           [](auto w, auto out) { return w.usage(out, info, {123, 45}); });
    verify("data: [DONE]\n\n", [](auto w, auto out) { return w.done(out); });
    CHECK(SseChunkWriter::http_end == "0\r\n\r\n");
    const auto overflow = SseChunkWriter{}.usage({}, info, {UINT64_MAX, 1});
    CHECK(overflow.error == WriteError::overflow && overflow.written == 0 && overflow.required == 0);
}

void hex_boundaries() {
    const auto prefix = choice + "\"content\":\"";
    for (std::size_t length : {255U, 256U, 4095U, 4096U}) {
        const std::string value(length - prefix.size() - tail.size() - 1, 'x');
        verify(prefix + value + "\"" + tail,
               [&](auto w, auto out) { return w.content(out, info, value); });
    }
}

} // namespace

int main() {
    escaping();
    variants();
    hex_boundaries();
}
