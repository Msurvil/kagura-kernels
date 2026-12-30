#include "chaos/server.hpp"
#include "check.hpp"

#include <array>

int main() {
    using chaos::Fault;
    using chaos::Kind;
    constexpr std::size_t clients = 48;
    chaos::MockStreamingServer server(clients);
    unsigned eligible = 0;
    unsigned detected = 0;
    for (std::uint64_t seed = 0; seed < 12; ++seed) {
        const auto script = chaos::ChaosScenarioGenerator(seed).generate(clients);
        const auto clean = server.replay(script);
        CHECK(clean.ok() && clean.finished == clients);
        for (const auto& event : script.events) {
            const bool admitted = event.kind != Kind::bad_json && event.kind != Kind::bad_http;
            for (const auto fault : {Fault::slot_leak, Fault::page_leak}) {
                const auto result = server.replay(script.events, {fault, event.id});
                if (!admitted) {
                    CHECK(result.ok() && result.injected_client == 0);
                    continue;
                }
                ++eligible;
                CHECK(result.injected_client == event.id);
                CHECK(result.active_slots == (fault == Fault::slot_leak ? 1U : 0U));
                if (fault == Fault::page_leak) {
                    const bool generated = event.kind != Kind::timeout || event.trigger > 1;
                    const auto pages = event.tokens == 32 ? 1U : generated ? 257U : 256U;
                    CHECK(result.leaked_pages == pages);
                } else {
                    CHECK(result.leaked_pages == 0);
                }
                CHECK(!result.ok() && result.open_fds == 0);
                ++detected;
            }
            const auto fd = server.replay(script.events, {Fault::fd_leak, event.id});
            CHECK(fd.injected_client == event.id && !fd.ok() && fd.open_fds == 1);
            const auto error = server.replay(script.events, {Fault::wrong_error, event.id});
            const bool malformed = !admitted || event.kind == Kind::bad_sse;
            CHECK(error.ok() != malformed);
            CHECK(error.wrong_status == (malformed ? 1U : 0U));
        }
        CHECK(server.replay(script) == clean);
    }
    CHECK(eligible > 900 && detected == eligible);
    const std::array<chaos::Event, 2> pair{{{12, 0, 32}, {45, 0, 32768}}};
    for (const auto& event : pair) {
        const auto wrong = server.replay(pair, {Fault::cross_client, event.id});
        CHECK(wrong.injected_client == event.id && wrong.corrupt_frames == 1);
        CHECK(!wrong.ok() && wrong.wrong_status == 0 && wrong.schedule_errors == 0);
        CHECK(wrong.trace_hash != server.replay(pair).trace_hash);
    }
}
