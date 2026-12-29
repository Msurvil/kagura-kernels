#include "check.hpp"
#include <ecore/governor.hpp>

#include <limits>

using namespace std::chrono_literals;

int main() {
    using ecore::Topology;
    using ecore::DesktopCoreGovernor;
    constexpr auto limit = ecore::max_logical_cpus;
    constexpr auto largest = std::numeric_limits<std::size_t>::max();
    CHECK(test::invalid([] { Topology::synthetic(0); }));
    CHECK(test::invalid([] { Topology::synthetic(largest, 1, 2); }));
    CHECK(test::invalid([] { Topology::synthetic(1, largest, 1, largest); }));
    CHECK(test::invalid([] { Topology::synthetic(1, 1, 0); }));
    CHECK(test::invalid([] { Topology::synthetic(1, 1, 1, 0); }));
    CHECK(test::invalid([] { Topology::synthetic(limit / 2, 1, 2); }));
    CHECK(test::invalid([] { Topology({{0, {limit}}}); }));
    CHECK(test::invalid([] { Topology({{0, {}}}); }));
    CHECK(test::invalid([] { Topology({{1, {7}}, {0, {7}}}); }));
    CHECK(test::invalid([] { Topology({{1, {2, 2}}}); }));

    const DesktopCoreGovernor full(Topology::synthetic(limit / 2, 0, 2));
    CHECK(full.compute_mask().all());
    CHECK(full.desktop_mask().none());
    CHECK(!full.pin_worker(limit));
    CHECK(!full.pin_worker(largest));
    CHECK(!full.worker_active(largest));
    CHECK(!full.wait_until_active(limit));

    for (const auto count : {1u, 16u}) {
        DesktopCoreGovernor homogeneous(Topology::synthetic(count));
        homogeneous.report_jitter(std::chrono::microseconds::max());
        CHECK(homogeneous.active_worker_count() == count);
        CHECK(homogeneous.desktop_mask().none());
    }
    const DesktopCoreGovernor few(Topology::synthetic(1, 2));
    CHECK(few.worker_count() == 1);
    CHECK(few.desktop_mask().count() == 2);

    const auto machine = Topology::synthetic(1, 1);
    CHECK(test::invalid([&] { DesktopCoreGovernor g(machine, {.recovery_samples = 0}); }));
    CHECK(test::invalid([&] { DesktopCoreGovernor g(machine, {.recovery_watermark = -1us}); }));
    CHECK(test::invalid([&] { DesktopCoreGovernor g(machine, {.jitter_watermark = 1000us}); }));
    CHECK(test::invalid([&] { DesktopCoreGovernor g(machine, {.jitter_watermark = 999us}); }));
}
