#include "check.hpp"
#include "prom_metrics/atomic.hpp"

#include <limits>

int main() {
    using prom_metrics::AtomicHistogram;
    using Counts = std::vector<std::uint64_t>;
    test::rejects([] { AtomicHistogram h({1, 1}); });
    test::rejects([] { AtomicHistogram h({2, 0}); });

    AtomicHistogram hist({0, 2, 5, 11});
    static_assert(noexcept(hist.observe(1)));
    test::check(!hist.observe(-1) && hist.sum() == 0);
    test::check(hist.snapshot().cumulative == Counts(5, 0));
    for (const auto value : Counts{0, 2, 1, 5, 11, 12, 1, 3, 9}) {
        test::check(hist.observe(value));
    }
    const auto read = hist.snapshot();
    test::check(read.cumulative == Counts{1, 4, 6, 8, 9});
    test::check(read.count == 9 && read.sum == 44);
    test::check(read.sum == hist.sum() && read.count == hist.count());

    AtomicHistogram unbounded({});
    test::check(unbounded.observe(0));
    test::check(unbounded.observe(12345));
    test::check(unbounded.snapshot().cumulative == Counts{2});
    test::check(unbounded.sum() == 12345);

    constexpr auto maximum = std::numeric_limits<std::uint64_t>::max();
    AtomicHistogram full({0, maximum});
    test::check(full.observe(maximum));
    test::check(!full.observe(1));
    test::check(full.observe(0));
    test::check(full.sum() == maximum && full.count() == 2);
    test::check(full.snapshot().cumulative == Counts{1, 2, 2});
}
