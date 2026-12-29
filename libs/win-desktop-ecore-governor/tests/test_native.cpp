#include "check.hpp"
#include <ecore/governor.hpp>

#include <thread>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include "../src/linux_topology.hpp"
#include <cerrno>
#include <sys/resource.h>
#endif

namespace test {

void check_pin(std::size_t cpu) {
#ifdef _WIN32
    GROUP_AFFINITY actual{};
    CHECK(GetThreadGroupAffinity(GetCurrentThread(), &actual));
    CHECK(actual.Group == cpu / ecore::group_width);
    CHECK(actual.Mask == (KAFFINITY{1} << (cpu % ecore::group_width)));
#else
    ecore::detail::NativeMask actual{};
    CHECK(sched_getaffinity(0, sizeof(actual), actual) == 0);
    CHECK(CPU_ISSET(cpu % CPU_SETSIZE, &actual[cpu / CPU_SETSIZE]));
    int total = 0;
    for (const auto& block : actual) {
        total += CPU_COUNT(&block);
    }
    CHECK(total == 1);
#endif
}

void check_priority() {
    using ecore::DesktopCoreGovernor;
    using ecore::Priority;
#ifdef _WIN32
    CHECK(DesktopCoreGovernor::set_priority(Priority::background));
    CHECK(GetThreadPriority(GetCurrentThread()) == THREAD_PRIORITY_BELOW_NORMAL);
    CHECK(DesktopCoreGovernor::set_priority(Priority::foreground));
    CHECK(GetThreadPriority(GetCurrentThread()) == THREAD_PRIORITY_NORMAL);
#else
    const int initial = getpriority(PRIO_PROCESS, 0);
    if (DesktopCoreGovernor::set_priority(Priority::background)) {
        CHECK(getpriority(PRIO_PROCESS, 0) == 5);
    } else {
        CHECK(initial > 5 && (errno == EACCES || errno == EPERM));
    }
    if (DesktopCoreGovernor::set_priority(Priority::foreground)) {
        CHECK(getpriority(PRIO_PROCESS, 0) == 0);
    } else {
        CHECK(errno == EACCES || errno == EPERM);
        CHECK(getpriority(PRIO_PROCESS, 0) >= 5);
    }
#endif
}

} // namespace test

int main() {
    const auto machine = ecore::Topology::detect();
    const ecore::DesktopCoreGovernor gov(machine);
    CHECK(gov.worker_count() > 0);
    CHECK(gov.worker_count() + gov.desktop_mask().count() == machine.logical_count());

    // Isolate changes to affinity and nice level from the test driver's thread.
    std::thread worker([&] {
        for (const auto i : {std::size_t{0}, gov.worker_count() - 1}) {
            CHECK(gov.pin_worker(i));
            test::check_pin(gov.worker_cpus()[i]);
            CHECK(!gov.pin_worker(gov.worker_count()));
            test::check_pin(gov.worker_cpus()[i]);
        }
        test::check_priority();
    });
    worker.join();
}
