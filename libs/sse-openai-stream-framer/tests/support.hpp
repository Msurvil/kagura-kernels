// SPDX-License-Identifier: MIT
#pragma once

#include "sse_framer/sse_framer.hpp"

#include <array>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <string_view>
#include <vector>

#define CHECK(...) do { if (!(__VA_ARGS__)) { \
    std::fprintf(stderr, "Check failed at line %d: %s\n", __LINE__, #__VA_ARGS__); \
    std::abort(); \
} } while (false)

namespace test {

constexpr sse::ChunkInfo info{"chatcmpl-example", 1700000000, "example-model"};

inline std::string chunk(std::string_view payload) {
    char header[2 * sizeof(std::size_t) + 3];
    std::snprintf(header, sizeof header, "%zx\r\n", payload.size());
    return std::string(header).append(payload).append("\r\n");
}

struct Event {
    std::string event;
    std::string data;
    bool done;
    bool operator==(const Event&) const = default;
};

struct Capture {
    std::vector<Event> events;
    void operator()(sse::SseEvent e) {
        CHECK(e.is_done == (e.data == "[DONE]"));
        events.push_back({std::string(e.event), std::string(e.data), e.is_done});
    }
};

} // namespace test
