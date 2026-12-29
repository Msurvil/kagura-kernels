#include "check.hpp"
#include <ecore/governor.hpp>

#include <limits>

namespace test {

void partition(const ecore::Topology& machine, std::size_t reserve) {
    const ecore::DesktopCoreGovernor gov(machine, {.reserved_tail_ecores = reserve});
    const auto efficient = machine.efficiency_cores();
    ecore::CpuMask expected, desktop;
    for (const auto& core : machine.performance_cores()) {
        for (const auto cpu : core.logical_cpus) {
            expected.set(cpu);
        }
    }
    for (std::size_t i = 0; i < efficient.size(); ++i) {
        for (const auto cpu : efficient[i].logical_cpus) {
            expected.set(cpu);
            if (efficient.size() - i <= reserve) {
                desktop.set(cpu);
            }
        }
    }
    CHECK(gov.desktop_mask() == desktop);
    CHECK((gov.compute_mask() & gov.desktop_mask()).none());
    CHECK((gov.compute_mask() | gov.desktop_mask()) == expected);
    CHECK(gov.worker_count() + desktop.count() == machine.logical_count());
    CHECK(gov.worker_count() != 0);
    CHECK(gov.active_worker_count() == gov.worker_count());

    ecore::CpuMask assigned;
    for (const auto cpu : gov.worker_cpus()) {
        CHECK(!assigned.test(cpu));
        assigned.set(cpu);
    }
    CHECK(assigned == gov.compute_mask());
}

} // namespace test

int main() {
    const ecore::DesktopCoreGovernor workstation(ecore::Topology::synthetic(8, 12));
    CHECK(workstation.worker_count() == 16);
    CHECK(workstation.desktop_mask().count() == 4);
    for (std::size_t cpu = 0; cpu < 20; ++cpu) {
        CHECK(workstation.compute_mask()[cpu] == (cpu < 16));
        CHECK(workstation.desktop_mask()[cpu] == (cpu >= 16));
    }
    const ecore::DesktopCoreGovernor smt(ecore::Topology::synthetic(8, 8, 2));
    CHECK(smt.worker_count() == 20);
    CHECK(smt.desktop_mask().count() == 4);
    CHECK(smt.desktop_mask()[20] && smt.desktop_mask()[23]);

    for (const auto count : {0u, 1u, 3u, 4u, 8u, 12u, 65u}) {
        const auto machine = ecore::Topology::synthetic(8, count, 2, 2);
        for (std::size_t n = 0; n <= count + 1; ++n) {
            test::partition(machine, n);
        }
        test::partition(machine, std::numeric_limits<std::size_t>::max());
    }
    const ecore::Topology sparse({{1, {0, 128}}, {0, {2, 4095}}, {0, {64, 65}}, {1, {63}}});
    test::partition(sparse, 1);
    const ecore::DesktopCoreGovernor gov(sparse, {.reserved_tail_ecores = 1});
    CHECK(gov.desktop_mask()[64] && gov.desktop_mask()[65]);
    CHECK(gov.compute_mask()[4095] && gov.compute_mask()[2]);
}
