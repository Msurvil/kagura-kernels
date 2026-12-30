#include "chaos/replay.hpp"
#include "check.hpp"

#include <array>

int main() {
    using chaos::Kind;
    const chaos::ChaosScenarioGenerator generator(UINT64_MAX);
    chaos::MockStreamingServer empty(0);
    CHECK(empty.replay(generator.generate(0)).ok() && empty.results().empty());
    CHECK(test::rejects<std::length_error>([&] { empty.replay(generator.generate(1)); }));
    CHECK(test::rejects<std::length_error>([&] { generator.generate(chaos::max_requests + 1); }));
    CHECK(test::rejects<std::length_error>([] { chaos::MockStreamingServer server(chaos::max_requests + 1); }));
    CHECK(test::rejects([] { chaos::ChaosScenarioGenerator generator_bad(0, static_cast<chaos::Arrivals>(9)); }));
    CHECK(test::rejects([] { chaos::validate({}, {chaos::Fault::none, 1}); }));
    CHECK(test::rejects([] { chaos::validate({}, {chaos::Fault::count}); }));

    chaos::MockStreamingServer server(2);
    const std::array<chaos::Event, 2> bounds{{
        {1, 0, 32, Kind::disconnect, 1, 15, 2},
        {UINT32_MAX, chaos::max_arrival, 32768, Kind::drip, chaos::max_interval, 15, 2}
    }};
    const auto report = server.replay(bounds);
    CHECK(report.ok() && report.peak_slots == 1);
    CHECK(server.results().back().finished_at == UINT32_MAX);
    CHECK(server.replay(bounds, {chaos::Fault::slot_leak, UINT32_MAX}).active_slots == 1);

    for (const auto& invalid : std::array<chaos::Event, 12>{{
            {0}, {1, chaos::max_arrival + 1}, {1, 0, 31}, {1, 0, 32769},
            {1, 0, 32, Kind::count}, {1, 0, 32, Kind::drip},
            {1, 0, 32, Kind::stream, 0}, {1, 0, 32, Kind::stream, 65},
            {1, 0, 32, Kind::disconnect, 1, 0}, {1, 0, 32, Kind::timeout, 1, 16},
            {1, 0, 32, Kind::bad_sse, 1, 16}, {1, 0, 32, Kind::bad_json, 1, 1, 3}
        }}) {
        CHECK(test::rejects([&] { server.replay(std::span(&invalid, 1)); }));
    }
    auto unordered = bounds;
    unordered.front().at = 12;
    unordered.back().at = 11;
    CHECK(test::rejects([&] { server.replay(unordered); }));
    unordered = bounds;
    unordered.back().id = 1;
    CHECK(test::rejects([&] { server.replay(unordered); }));
    CHECK(server.replay(bounds) == report);

    // Exhaust the valid per-client combinations at the last legal arrival.
    // Reuse one server so stale state would affect the next combination.
    constexpr std::array statuses{
        chaos::Status::ok, chaos::Status::disconnected, chaos::Status::ok, chaos::Status::timeout,
        chaos::Status::bad_json, chaos::Status::bad_http, chaos::Status::bad_sse
    };
    static_assert(statuses.size() == static_cast<std::size_t>(Kind::count));
    for (std::size_t i = 0; i < statuses.size(); ++i) {
        const auto kind = static_cast<Kind>(i);
        for (auto tokens : {chaos::tiny_tokens, chaos::huge_tokens}) {
            for (chaos::Tick period = kind == Kind::drip ? 2U : 1U; period <= chaos::max_interval; ++period) {
                for (std::uint32_t trigger = 1; trigger < chaos::stream_tokens; ++trigger) {
                    for (std::uint32_t mutation = 0; mutation < 3; ++mutation) {
                        const chaos::Event event{UINT32_MAX, chaos::max_arrival, tokens, kind,
                                                 period, trigger, mutation};
                        CHECK(server.replay(std::span(&event, 1)).ok());
                        CHECK(server.results()[0].status == statuses[i]);
                    }
                }
            }
        }
    }
}
