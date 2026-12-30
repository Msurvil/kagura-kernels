#include "check.hpp"
#include "prom_metrics/atomic.hpp"

#include <bit>
#include <limits>
#include <type_traits>

int main() {
    using namespace prom_metrics;
    static_assert(alignof(AtomicCounter) == cache_line && sizeof(AtomicCounter) == cache_line);
    static_assert(alignof(AtomicGauge) == cache_line && sizeof(AtomicGauge) == cache_line);
    static_assert(alignof(AtomicHistogram) == cache_line && sizeof(AtomicHistogram) % cache_line == 0);
    static_assert(!std::is_copy_constructible_v<AtomicCounter>);
    static_assert(!std::is_copy_constructible_v<AtomicGauge>);
    static_assert(noexcept(AtomicCounter{}.inc()) && noexcept(AtomicGauge{}.set(1.0)));

    AtomicCounter counter;
    test::check(!counter.inc(-1));
    test::check(counter.value() == 0);
    test::check(counter.inc() && counter.inc(17) && counter.inc(0));
    test::check(counter.value() == 18);
    constexpr auto maximum = std::numeric_limits<std::uint64_t>::max();
    test::check(!counter.inc(maximum) && counter.value() == 18);
    test::check(counter.inc(maximum - 18));
    test::check(!counter.inc() && counter.value() == maximum);

    AtomicGauge gauge;
    test::check(gauge.value() == 0);
    gauge.set(-10.25);
    gauge.add(2.5);
    test::check(gauge.value() == -7.75);
    constexpr auto negative_zero = std::bit_cast<double>(std::uint64_t{1} << 63);
    gauge.set(negative_zero);
    test::check(std::bit_cast<std::uint64_t>(gauge.value()) == (std::uint64_t{1} << 63));
    gauge.set(8589934593.0);
    test::check(gauge.value() == 8589934593.0);
}
