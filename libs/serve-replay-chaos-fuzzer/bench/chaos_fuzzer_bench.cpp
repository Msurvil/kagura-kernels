#include "chaos/replay.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <stdexcept>

namespace {
using Clock = std::chrono::steady_clock;
constexpr std::uint64_t seed = 42;
constexpr std::size_t requests = 32'768;
constexpr std::array faults{chaos::Fault::slot_leak, chaos::Fault::page_leak, chaos::Fault::fd_leak,
                            chaos::Fault::wrong_error, chaos::Fault::cross_client};

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

template<std::size_t runs, class Work>
double median_seconds(Work work) {
    std::array<double, runs> seconds{};
    for (auto& duration : seconds) {
        const auto start = Clock::now();
        work();
        duration = std::chrono::duration<double>(Clock::now() - start).count();
    }
    std::sort(seconds.begin(), seconds.end());
    return seconds[runs / 2];
}

chaos::Report measure(const chaos::Script& script, std::string_view label) {
    chaos::MockStreamingServer server(requests);
    const auto warm = server.replay(script);
    require(warm.ok(), "unclean warmup");
    const auto seconds = median_seconds<5>([&] {
        require(server.replay(script) == warm, "replay divergence");
    });
    std::vector<chaos::Tick> latency;
    latency.reserve(requests);
    for (std::size_t i = 0; i < requests; ++i) {
        latency.push_back(server.results()[i].finished_at - script.events[i].at);
    }
    std::sort(latency.begin(), latency.end());
    const auto percentile = [&](std::size_t p) { return latency[(requests * p + 99) / 100 - 1]; };
    std::cout << label << " requests/s=" << requests / seconds << " peak_slots=" << warm.peak_slots
              << " peak_pages=" << warm.peak_pages << " blocked_ticks=" << warm.blocked_ticks
              << " latency_ticks(p50/p95/p99)=" << percentile(50) << '/' << percentile(95)
              << '/' << percentile(99) << " hash=" << warm.trace_hash << '\n';
    return warm;
}

void coverage(const chaos::Script& burst, const chaos::Report& report) {
    using chaos::Kind;
    using Row = std::array<std::size_t, faults.size()>;
    std::array<Row, static_cast<std::size_t>(Kind::count)> detected{};
    Row totals{};
    chaos::MockStreamingServer server(2);
    for (const auto& e : burst.events) {
        // Isolate each injection with one overlapping, healthy peer. Every
        // generated reader with a visible frame reads before this peer exits.
        const std::array pair{e, chaos::Event{UINT32_MAX}};
        const bool admitted = e.kind != Kind::bad_http && e.kind != Kind::bad_json;
        const bool readable = admitted && e.kind != Kind::timeout &&
                              (e.kind != Kind::bad_sse || e.trigger > 1);
        const std::array eligible{admitted, admitted, true, !admitted || e.kind == Kind::bad_sse, readable};
        for (std::size_t j = 0; j < faults.size(); ++j) {
            const auto check = server.replay(pair, {faults[j], e.id});
            if (!eligible[j]) {
                require(check.ok() && !check.injected_client, "unexpected injection");
                continue;
            }
            const auto v = check.violations();
            const std::array observed{v.slots, v.pages, v.descriptors, v.statuses, v.responses};
            require(check.injected_client == e.id && observed[j] && !v.scheduling &&
                    std::count(observed.begin(), observed.end(), true) == 1, "missed or misclassified fault");
            ++detected[static_cast<std::size_t>(e.kind)][j];
            ++totals[j];
        }
    }
    std::cout << "Detected injections by client kind (all eligible cases required)\n"
              << std::setw(13) << "kind" << std::setw(9) << "32" << std::setw(9) << "32768";
    for (auto fault : faults) {
        std::cout << std::setw(14) << chaos::name(fault);
    }
    std::cout << '\n';
    for (std::size_t i = 0; i < detected.size(); ++i) {
        std::cout << std::setw(13) << chaos::name(static_cast<Kind>(i));
        for (auto n : report.coverage[i]) {
            std::cout << std::setw(9) << n;
        }
        for (auto n : detected[i]) {
            std::cout << std::setw(14) << n;
        }
        std::cout << '\n';
    }
    std::cout << std::setw(31) << "total detected";
    for (auto n : totals) {
        std::cout << std::setw(14) << n;
    }
    std::cout << '\n';
}

void shrink(chaos::Script script, chaos::Fault fault, std::size_t expected) {
    script.injection.fault = fault;
    chaos::ShrinkResult reduced;
    const auto seconds = median_seconds<3>([&] {
        reduced = chaos::shrink_seed_event_subset(script);
    });
    const auto json = chaos::encode_script(reduced.script);
    const auto replay = chaos::MockStreamingServer(expected).replay(chaos::decode_script(json));
    require(!replay.ok() && replay == reduced.after && reduced.script.events.size() == expected,
            "failed reproducer");
    std::cout << "shrink " << chaos::name(fault) << " " << requests << " -> " << expected
              << " probes=" << reduced.probes << " ms=" << seconds * 1000.0
              << " removed/s=" << static_cast<double>(requests - expected) / seconds
              << " json_bytes=" << json.size() << '\n';
}
} // namespace

int main() {
    try {
        std::cout << std::fixed << std::setprecision(2) << "seed=" << seed << " requests=" << requests
                  << " median of 5 replays and 3 shrinks\n";
        const auto mixed = chaos::ChaosScenarioGenerator(seed).generate(requests);
        const auto burst = chaos::ChaosScenarioGenerator(seed, chaos::Arrivals::simultaneous).generate(requests);
        measure(mixed, "mixed");
        const auto report = measure(burst, "simultaneous");
        require(report.peak_slots >= 20'000, "insufficient concurrency");
        coverage(burst, report);
        shrink(mixed, chaos::Fault::page_leak, 1);
        shrink(mixed, chaos::Fault::cross_client, 2);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
