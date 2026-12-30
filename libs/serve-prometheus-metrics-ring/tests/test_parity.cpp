#include "check.hpp"
#include "parser.hpp"
#include "prom_metrics/recent.hpp"
#include "prom_metrics/registry.hpp"

#include <algorithm>
#include <random>

int main() {
    using namespace prom_metrics;
    using namespace std::chrono_literals;
    const std::vector<std::uint64_t> bounds{0, 1, 19, 100, 500, 997, 1000, 10000};
    Registry a, b;
    auto& first = a.add_histogram("latency", "Time", bounds, {{"z", "1"}, {"a", "x"}});
    a.add_histogram("latency", "Time", bounds, {{"z", "1"}, {"a", "a"}});
    a.add_gauge("z", "Z").set(0.125);
    a.add_counter("count", "Calls").inc(10000);
    b.add_counter("count_total", "Calls").inc(10000);
    b.add_gauge("z", "Z").set(0.125);
    b.add_histogram("latency", "Time", bounds, {{"a", "a"}, {"z", "1"}});
    auto& second = b.add_histogram("latency", "Time", bounds, {{"a", "x"}, {"z", "1"}});

    std::mt19937_64 generator(0x5eed);
    std::vector<std::uint64_t> reference(bounds.size() + 1);
    std::vector<std::uint64_t> samples;
    std::uint64_t sum = 0;
    const auto now = RecentRing::Clock::time_point{};
    RecentRing ring(317, 3s);
    for (unsigned i = 0; i < 10000; ++i) {
        const auto value = generator() % 12001;
        samples.push_back(value);
        first.observe(value);
        ring.observe(value, now);
        sum += value;
        for (std::size_t bin = 0; bin < bounds.size(); ++bin) {
            reference[bin] += value <= bounds[bin];
        }
        ++reference.back();
    }
    for (auto it = samples.rbegin(); it != samples.rend(); ++it) {
        second.observe(*it);
    }
    test::check(first.sum() == sum && first.snapshot().cumulative == reference);
    const auto recent = ring.summary(now);
    std::vector<std::uint64_t> latest(samples.end() - 317, samples.end());
    std::sort(latest.begin(), latest.end());
    const auto rank = [&](std::size_t p) { return latest[(p * latest.size() + 99) / 100 - 1]; };
    test::check(!recent.complete && recent.count == 317);
    test::check(recent.p50 == rank(50) && recent.p90 == rank(90));
    test::check(recent.p95 == rank(95) && recent.p99 == rank(99));

    std::string left, right;
    for (auto format : {Format::prometheus, Format::open_metrics}) {
        a.render_prometheus(left, format);
        b.render_prometheus(right, format);
        test::check(left == right);
        const auto result = test::parse(left, format == Format::open_metrics);
        const auto& series = result[1].samples;
        const auto offset = reference.size() + 2;
        test::check(series.size() == offset * 2);
        for (std::size_t i = 0; i < reference.size(); ++i) {
            test::check(series[i].value == "0");
            test::check(series[offset + i].value == std::to_string(reference[i]));
        }
        test::check(series[series.size() - 2].value == std::to_string(sum));
    }
}
