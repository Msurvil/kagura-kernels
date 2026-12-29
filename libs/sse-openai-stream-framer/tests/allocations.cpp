// SPDX-License-Identifier: MIT
#include "support.hpp"

#include <new>

namespace {
std::size_t allocations = 0;
}

void* operator new(std::size_t n) {
    ++allocations;
    if (void* p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc{};
}

void* operator new[](std::size_t n) { return ::operator new(n); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

int main() {
    using namespace sse;
    std::array<char, 1024> scratch{};
    std::array<char, 1024> output{};
    std::size_t events = 0;
    auto on_event = [&](SseEvent event) {
        CHECK(!event.data.empty());
        ++events;
    };
    const auto before = allocations;
    for (auto mode : {Framing::sse, Framing::http_chunked}) {
        SseChunkWriter writer(mode);
        SseStreamParser parser(scratch, mode);
        auto feed = [&](WriteResult result) {
            CHECK(result);
            for (std::size_t i = 0; i < result.written; ++i) {
                CHECK(parser.feed({output.data() + i, 1}, on_event));
            }
        };
        feed(writer.content(output, test::info, "Hello 🌊!\n"));
        feed(writer.reasoning(output, test::info, "think"));
        feed(writer.tool_call(output, test::info, {0, "{\"x\":", "id", "fn"}));
        feed(writer.finish(output, test::info, "tool_calls"));
        feed(writer.usage(output, test::info, {101, 22}));
        feed(writer.done(output));
        if (mode == Framing::http_chunked) CHECK(parser.feed(writer.http_end, on_event));
        CHECK(parser.finish() == ParseError::none);
    }
    CHECK(events == 12);
    CHECK(before == allocations);
}
