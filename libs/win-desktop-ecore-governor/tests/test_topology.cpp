#include "check.hpp"
#include <ecore/topology.hpp>

int main() {
    for (const auto count : {8u, 12u}) {
        const auto machine = ecore::Topology::synthetic(8, count, 2);
        CHECK(machine.performance_cores().size() == 8);
        CHECK(machine.efficiency_cores().size() == count);
        CHECK(machine.logical_count() == 16 + count);
        CHECK(machine.performance_cores().back().logical_cpus.back() == 15);
        CHECK(machine.efficiency_cores().front().logical_cpus.front() == 16);
    }

    const auto uniform = ecore::Topology::synthetic(16);
    CHECK(uniform.performance_cores().size() == 16);
    CHECK(uniform.efficiency_cores().empty());

    // Classes need not be binary, dense or in physical address order.
    const ecore::Topology mixed({{0, {80}}, {19, {67, 4}}, {7, {2}}, {19, {0, 70}}});
    CHECK(mixed.logical_count() == 6);
    CHECK(mixed.performance_cores().size() == 2);
    CHECK(mixed.performance_cores()[0].logical_cpus[0] == 0);
    CHECK(mixed.performance_cores()[1].logical_cpus[0] == 4);
    CHECK(mixed.efficiency_cores().size() == 2);
    CHECK(mixed.efficiency_cores()[0].efficiency_class == 7);
    CHECK(mixed.efficiency_cores()[1].logical_cpus[0] == 80);
}
