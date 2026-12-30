#include "chaos/replay.hpp"
#include "check.hpp"

namespace test {

void verify_minimum(const chaos::Script& script, std::size_t expected) {
    const auto reduced = chaos::shrink_seed_event_subset(script);
    CHECK(reduced.script.seed == script.seed);
    CHECK(reduced.script.events.size() == expected);
    CHECK(reduced.script.injection.target == reduced.before.injected_client);
    CHECK(reduced.after.injected_client == reduced.before.injected_client);
    CHECK(reduced.after.violations() == reduced.before.violations());
    CHECK(!reduced.after.ok());
    const auto encoded = chaos::encode_script(reduced.script);
    const auto restored = chaos::decode_script(encoded);
    CHECK(restored == reduced.script && encoded.size() < 220);
    chaos::MockStreamingServer server(expected);
    CHECK(server.replay(restored) == reduced.after);
    CHECK(chaos::shrink_seed_event_subset(restored).script == restored);
    for (std::size_t i = 0; i < expected; ++i) {
        auto one_less = restored;
        one_less.events.erase(one_less.events.begin() + static_cast<std::ptrdiff_t>(i));
        CHECK(server.replay(one_less).ok());
    }
}

} // namespace test

int main() {
    using chaos::Fault;
    auto script = chaos::ChaosScenarioGenerator(UINT64_MAX).generate(257);
    CHECK(test::rejects([&] { chaos::shrink_seed_event_subset(script); }));
    for (const auto fault : {Fault::slot_leak, Fault::page_leak, Fault::fd_leak, Fault::wrong_error}) {
        script.injection = {fault};
        test::verify_minimum(script, 1);
    }
    script.injection = {Fault::cross_client};
    test::verify_minimum(script, 2);

    // A failing pair in opposite halves forces smaller deletion partitions.
    for (auto& e : script.events) {
        e.at = 40;
        e.kind = chaos::Kind::bad_http;
    }
    script.events.front().kind = chaos::Kind::stream;
    script.events.back().kind = chaos::Kind::stream;
    script.injection.target = script.events.back().id;
    test::verify_minimum(script, 2);
    const auto pair = chaos::shrink_seed_event_subset(script);
    CHECK(pair.script.events.front() == script.events.front());
    CHECK(pair.script.events.back() == script.events.back());
    CHECK(pair.probes > 2);

    script.injection.fault = Fault::page_leak;
    const auto single = chaos::shrink_seed_event_subset(script);
    CHECK(single.probes <= 9 && single.script.events.front() == script.events.back());
    CHECK(chaos::shrink_seed_event_subset(single.script).probes == 0);
}
