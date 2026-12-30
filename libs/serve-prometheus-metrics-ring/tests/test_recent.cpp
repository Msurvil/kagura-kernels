#include "check.hpp"
#include "prom_metrics/recent.hpp"

#include <limits>

int main() {
    using namespace std::chrono_literals;
    using prom_metrics::RecentRing;
    using Time = RecentRing::Clock::time_point;
    test::rejects([] { RecentRing log(0, 1s); });
    test::rejects([] { RecentRing log(1, 0ms); });
    test::rejects([] { RecentRing log(1, -1s); });

    const auto start = Time{} + 100s;
    RecentRing log(100, 2s);
    test::check(!log.observe(-1, start));
    const auto empty = log.summary(start);
    test::check(empty.complete && empty.count == 0 && empty.p50 == 0 && empty.per_second == 0);
    for (unsigned i = 100; i > 0; --i) {
        test::check(log.observe(i, start));
    }
    const auto full = log.summary(start + 1999ms);
    test::check(full.count == 100 && full.per_second == 50.0 && full.complete);
    test::check(full.p50 == 50 && full.p90 == 90 && full.p95 == 95 && full.p99 == 99);
    test::check(log.summary(start + 2s).count == 0);
    test::check(log.observe(101, start + 1s));
    test::check(log.observe(102, start + 1s));
    const auto wrapped = log.summary(start + 1s);
    test::check(wrapped.count == 100 && !wrapped.complete && wrapped.p99 == 101);
    const auto expired = log.summary(start + 2s);
    test::check(expired.complete && expired.count == 2 && expired.per_second == 1.0);
    test::check(expired.p50 == 101 && expired.p99 == 102);

    RecentRing one(1, 250ms);
    for (unsigned i = 0; i < 100; ++i) {
        const auto time = start + i * 250ms;
        test::check(one.observe(i, time));
        const auto latest = one.summary(time);
        test::check(latest.complete && latest.per_second == 4.0 && latest.p50 == i);
    }
    RecentRing unsorted(4, 1s);
    unsorted.observe(0, start + 800ms);
    unsorted.observe(10, start - 100ms);
    unsorted.observe(std::numeric_limits<std::uint64_t>::max(), start);
    unsorted.observe(41, start + 901ms);
    const auto partial = unsorted.summary(start + 900ms);
    test::check(partial.count == 2 && partial.p50 == 0);
    test::check(partial.p99 == std::numeric_limits<std::uint64_t>::max());
}
