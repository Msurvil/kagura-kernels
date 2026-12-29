#include "check.hpp"
#include <ecore/governor.hpp>

using namespace std::chrono_literals;

int main() {
    ecore::DesktopCoreGovernor gov(ecore::Topology::synthetic(8, 12, 2, 2));
    const auto desktop = gov.desktop_mask();
    const auto compute = gov.compute_mask();
    CHECK(gov.active_worker_count() == 32);
    gov.report_jitter(2000us);
    CHECK(gov.active_worker_count() == 32);

    for (std::size_t dropped = 1; dropped <= 8; ++dropped) {
        gov.report_jitter(2001us);
        CHECK(gov.active_worker_count() == 32 - dropped * 2);
        for (std::size_t id = 0; id < gov.worker_count(); ++id) {
            CHECK(gov.worker_active(id) == (id < 32 - dropped * 2));
        }
    }
    gov.report_jitter(100ms);
    CHECK(gov.active_worker_count() == 16);
    for (const auto interrupt : {1001us, 2000us, 2001us, -1us}) {
        gov.report_jitter(0us);
        gov.report_jitter(1000us);
        gov.report_jitter(interrupt);
        CHECK(gov.active_worker_count() == 16);
    }

    for (std::size_t k = 0; k < 8; ++k) {
        gov.report_jitter(1000us);
        gov.report_jitter(1000us);
        CHECK(gov.active_worker_count() == 16 + k * 2);
        gov.report_jitter(1000us);
        CHECK(gov.active_worker_count() == 18 + k * 2);
    }
    gov.report_jitter(0us);
    CHECK(gov.active_worker_count() == gov.worker_count());
    CHECK(gov.desktop_mask() == desktop);
    CHECK(gov.compute_mask() == compute);

    // Parking follows physical boundaries even when SMT widths differ.
    const ecore::Topology mixed({{0, {1, 17}}, {1, {9}}, {0, {3}}, {0, {10, 25, 26}}});
    ecore::DesktopCoreGovernor variable(mixed, {.reserved_tail_ecores = 0, .recovery_samples = 1});
    CHECK(variable.worker_cpus()[0] == 9);
    variable.report_jitter(3ms);
    CHECK(variable.active_worker_count() == 4);
    variable.report_jitter(3ms);
    CHECK(variable.active_worker_count() == 3);
    variable.report_jitter(3ms);
    CHECK(variable.active_worker_count() == 1);
    variable.report_jitter(0us);
    CHECK(variable.active_worker_count() == 3);
}
