#pragma once

#include "chaos/scenario.hpp"

#include <array>
#include <string_view>

namespace chaos {

enum class Status : std::uint16_t {
    ok = 200, bad_http = 400, timeout = 408, bad_json = 422, disconnected = 499, bad_sse = 502
};

namespace wire {

// The fixture accepts exactly the canonical request and frame grammar used
// here. Buffers own their bytes, including any deliberately invalid syntax.
struct Message {
    std::array<char, 160> bytes{};
    std::size_t length = 0;
    std::string_view view() const noexcept { return {bytes.data(), length}; }
};

struct Request {
    std::uint32_t id = 0;
    std::uint32_t tokens = 0;
    bool operator==(const Request&) const = default;
};

struct Frame {
    std::uint32_t id = 0;
    std::uint32_t sequence = 0;
    std::uint32_t token = 0;
    bool operator==(const Frame&) const = default;
};

Message request(const Event& event);
Status parse_request(std::string_view bytes, Request& out) noexcept;
Message data(Frame frame, bool malformed = false, std::uint32_t mutation = 0);
Status parse_data(std::string_view bytes, Frame& out) noexcept;
inline constexpr std::string_view done = "data: [DONE]\n\n";

} // namespace wire
} // namespace chaos
