#include "check.hpp"
#include "parser.hpp"
#include "prom_metrics/recent.hpp"
#include "prom_metrics/registry.hpp"

#include <array>
#include <barrier>
#include <thread>

int main() {
    using namespace prom_metrics;
    constexpr unsigned workers = 8;
    constexpr unsigned iterations = 100000;
    constexpr auto total = workers * iterations;
    Registry registry;
    auto& counter = registry.add_counter("events", "Events");
    auto& gauge = registry.add_gauge("work", "Work");
    auto& hist = registry.add_histogram("latency", "Latency", {0, 1, 2, 4, 7, 8});
    RecentRing recent(total, std::chrono::seconds(1));
    RecentRing contended(3, std::chrono::seconds(1));
    const auto time = RecentRing::Clock::time_point{};
    std::barrier start(workers + 1);
    std::atomic<unsigned> finished{0};
    std::array<std::thread, workers> threads;
    for (unsigned id = 1; id <= workers; ++id) {
        threads[id - 1] = std::thread([&, id] {
            start.arrive_and_wait();
            for (unsigned i = 0; i < iterations; ++i) {
                test::check(counter.inc());
                gauge.add(1);
                test::check(hist.observe(id));
                test::check(recent.observe(id, time));
                contended.observe(id, time);
            }
            ++finished;
        });
    }

    start.arrive_and_wait();
    std::string text;
    std::uint64_t last = 0;
    do {
        registry.render_prometheus(text);
        const auto families = test::parse(text);
        const auto count = test::number<std::uint64_t>(families[1].samples.back().value);
        test::check(count >= last && count <= total);
        last = count;
        const auto samples = contended.summary(time);
        test::check(samples.count <= 3 && samples.p99 <= 8);
        test::check(samples.count == 0 || samples.p50 >= 1);
        std::this_thread::yield();
    } while (finished.load() != workers);
    for (auto& thread : threads) {
        thread.join();
    }

    test::check(counter.value() == total && gauge.value() == total);
    const auto snapshot = hist.snapshot();
    test::check(snapshot.sum == 3600000 && snapshot.count == total);
    test::check(snapshot.cumulative == std::vector<std::uint64_t>{
        0, 100000, 200000, 400000, 700000, 800000, 800000});
    const auto all = recent.summary(time);
    test::check(all.complete && all.count == total && all.p50 == 4 && all.p99 == 8);
    registry.render_prometheus(text, Format::open_metrics);
    const auto result = test::parse(text, true);
    test::check(result[0].samples[0].value == "800000");
    test::check(result[1].samples[7].value == "3600000");
    test::check(result[1].samples[8].value == "800000");
}
