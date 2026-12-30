#include "chaos/server.hpp"
#include "check.hpp"

#include <array>

int main() {
    using chaos::Kind;
    using chaos::Result;
    using chaos::Status;
    const std::array<chaos::Event, 8> events{{
        {1, 5, 32, Kind::stream},
        {2, 5, 32768, Kind::disconnect, 3, 3},
        {3, 5, 32, Kind::drip, 5},
        {4, 5, 32, Kind::timeout, 9, 8},
        {5, 5, 32, Kind::bad_json},
        {6, 5, 32, Kind::bad_http},
        {7, 5, 32, Kind::bad_sse, 2, 2},
        {8, 5, 32, Kind::timeout, 1, 5}
    }};
    chaos::MockStreamingServer server(events.size());
    const auto report = server.replay(events);
    CHECK(report.ok());
    CHECK(report.peak_slots == 6 && report.peak_pages == 262);
    const auto results = server.results();
    CHECK(results.size() == events.size());
    CHECK(results[0] == Result{Status::ok, 22, 16, 0});
    CHECK(results[1] == Result{Status::disconnected, 14, 3, 5});
    CHECK(results[2] == Result{Status::ok, 90, 16, 59});
    CHECK(results[3] == Result{Status::timeout, 13, 0, 5});
    CHECK(results[4] == Result{Status::bad_json, 5, 0, 0});
    CHECK(results[5] == Result{Status::bad_http, 5, 0, 0});
    CHECK(results[6] == Result{Status::bad_sse, 9, 1, 1});
    CHECK(results[7] == Result{Status::timeout, 10, 4, 0});
    CHECK(report.blocked_ticks == 70);
    CHECK(report.finished == events.size());

    // The next admission at the same tick as an earlier disconnect must
    // reuse the slot without inheriting its queued frame or huge page lease.
    const std::array<chaos::Event, 3> reuse{{
        {1, 0, 32768, Kind::disconnect, 4, 1},
        {7, 4, 32, Kind::stream},
        {9, 21, 32, Kind::stream}
    }};
    const auto clean = server.replay(reuse);
    CHECK(clean.ok() && clean.peak_slots == 1 && clean.peak_pages == 257);
    CHECK(server.results()[2].frames == chaos::stream_tokens);
    CHECK(server.replay(reuse, {chaos::Fault::cross_client}).injected_client == 0);
    CHECK(server.replay(events) == report);
}
