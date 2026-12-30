#include "serve/http.hpp"
#include "serve/sse.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>

namespace {

using clock_type = std::chrono::steady_clock;
constexpr std::size_t batch = 128;
constexpr std::size_t rounds = 2048;
constexpr std::string_view event =
    "{\"type\":\"update\",\"id\":123456,\"message\":\""
    "Streaming bytes through a persistent connection. "
    "Each record has the same size and the same JSON fields. "
    "Timing includes the chunk size and line delimiters.\",\"done\":false}";

void require(bool ok) {
    if (!ok) std::abort();
}

template<class Run>
void measure(const char* name, const char* unit, std::size_t bytes, Run run) {
    std::array<double, 5> times{};
    const auto expected = run();
    std::size_t checksum = 0;
    for (auto& elapsed : times) {
        const auto start = clock_type::now();
        for (std::size_t i = 0; i < rounds; ++i) checksum += run();
        elapsed = std::chrono::duration<double>(clock_type::now() - start).count();
    }
    require(checksum == expected * rounds * times.size());
    std::sort(times.begin(), times.end());
    const double seconds = times[times.size() / 2];
    const double rate = static_cast<double>(batch * rounds) / seconds;
    const double gbps = static_cast<double>(bytes * rounds) / seconds / 1e9;
    std::printf("%-17s %7.3f GB/s  %12.0f %s/s  %8.1f ns/op  checksum=%zu\n",
                name, gbps, rate, unit, 1e9 / rate, checksum);
}

void http(const char* name, std::string_view wire) {
    serve::request_parser parser;
    measure(name, "requests", batch * wire.size(), [&] {
        std::size_t total = 0;
        for (std::size_t i = 0; i < batch; ++i) {
            parser.reset();
            const auto r = parser.parse(wire);
            require(r.state == serve::status::complete && r.consumed == wire.size());
            const auto& req = parser.request();
            total += req.path.size() + req.header("host")->size();
            for (const auto data : req.body()) total += data.size();
        }
        return total;
    });
}

} // namespace

int main() {
    constexpr std::string_view fixed =
        "POST /v1/events?seq=123 HTTP/1.1\r\nHost: example.test\r\n"
        "Content-Type: application/json\r\nConnection: keep-alive\r\n"
        "Content-Length: 11\r\n\r\n{\"ok\":true}";
    constexpr std::string_view chunked =
        "POST /v1/events?seq=123 HTTP/1.1\r\nHost: example.test\r\n"
        "Content-Type: application/json\r\nConnection: keep-alive\r\n"
        "Transfer-Encoding: chunked\r\n\r\n6\r\n{\"ok\":\r\n5\r\ntrue}\r\n0\r\n\r\n";
    std::array<char, 32768> wire{};
    const auto encode = [&] {
        std::span<char> dest(wire);
        dest = dest.subspan(serve::sse::write_headers(dest));
        for (std::size_t i = 0; i < batch; ++i) {
            const auto n = serve::sse::write_event(dest, event);
            require(n > 0);
            dest = dest.subspan(n);
        }
        dest = dest.subspan(serve::sse::write_end(dest));
        return wire.size() - dest.size();
    };
    const auto n = encode();
    std::printf("Median of 5 x %zu operations. HTTP %zu/%zu bytes. "
                "SSE %zu events x %zu bytes, %zu wire bytes.\n",
                rounds * batch, fixed.size(), chunked.size(), batch, event.size(), n);
    http("HTTP fixed", fixed);
    http("HTTP chunked", chunked);
    measure("SSE encode", "events", n, encode);
    std::array<char, 256> line{};
    std::array<char, 512> value{};
    measure("SSE decode", "events", n, [&] {
        std::string_view rest(wire.data(), n);
        serve::sse::decoder decoder(line, value);
        std::size_t total = 0;
        while (!rest.empty()) {
            const auto r = decoder.feed(rest);
            require(r.consumed > 0);
            rest.remove_prefix(r.consumed);
            if (r.state == serve::status::event) total += decoder.value().size();
            else require(r.state == serve::status::complete);
        }
        require(decoder.finish().state == serve::status::complete && total == batch * event.size());
        return total;
    });
    return 0;
}
