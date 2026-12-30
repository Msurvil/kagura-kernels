#include "chaos/protocol.hpp"
#include "check.hpp"

#include <string>

int main() {
    using chaos::Status;
    namespace wire = chaos::wire;
    chaos::Event event{UINT32_MAX, 0, chaos::huge_tokens};
    const auto request = wire::request(event);
    wire::Request parsed;
    CHECK(wire::parse_request(request.view(), parsed) == Status::ok);
    CHECK(parsed == wire::Request{event.id, event.tokens});
    for (std::size_t n = 0; n < request.length; ++n) {
        CHECK(wire::parse_request(request.view().substr(0, n), parsed) == Status::bad_http);
    }
    const wire::Frame frame{UINT32_MAX, chaos::stream_tokens, UINT32_MAX};
    const auto data = wire::data(frame);
    wire::Frame actual;
    CHECK(wire::parse_data(data.view(), actual) == Status::ok && actual == frame);
    for (std::size_t n = 0; n < data.length; ++n) {
        CHECK(wire::parse_data(data.view().substr(0, n), actual) == Status::bad_sse);
    }
    for (std::uint32_t i = 0; i < 3; ++i) {
        event.mutation = i;
        event.kind = chaos::Kind::bad_json;
        CHECK(wire::parse_request(wire::request(event).view(), parsed) == Status::bad_json);
        event.kind = chaos::Kind::bad_http;
        CHECK(wire::parse_request(wire::request(event).view(), parsed) == Status::bad_http);
        CHECK(wire::parse_data(wire::data(frame, true, i).view(), actual) == Status::bad_sse);
    }
    CHECK(actual == frame);
    CHECK(wire::parse_data(wire::done, actual) == Status::ok && actual == wire::Frame{});
    CHECK(wire::parse_data("data: [DONE]\n", actual) == Status::bad_sse);
    CHECK(wire::parse_data("data: {\"id\":1,\"seq\":1,\"token\":0}\n\n", actual) == Status::ok);
    for (const auto id : {"0", "-1", "+1", "01", "4294967296", "1.5", "null", ""}) {
        const auto prefix = std::string("data: {\"id\":") + id;
        CHECK(wire::parse_data(prefix + ",\"seq\":1,\"token\":0}\n\n", actual) == Status::bad_sse);
    }
    CHECK(wire::parse_data(wire::data({1, 0, 0}).view(), actual) == Status::bad_sse);
    CHECK(wire::parse_data(wire::data({1, 17, 0}).view(), actual) == Status::bad_sse);
    event.kind = chaos::Kind::stream;
    event.tokens = 33;
    CHECK(wire::parse_request(wire::request(event).view(), parsed) == Status::bad_json);
}
