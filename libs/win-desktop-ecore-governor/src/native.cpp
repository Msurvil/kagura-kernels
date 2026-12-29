#include <ecore/governor.hpp>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include "linux_topology.hpp"
#include <sys/resource.h>
#endif

namespace ecore {

bool DesktopCoreGovernor::pin_worker(std::size_t worker_idx) const noexcept {
    if (worker_idx >= cpus_.size()) {
        return false;
    }
    const auto id = cpus_[worker_idx];
#ifdef _WIN32
    GROUP_AFFINITY target{};
    target.Group = static_cast<WORD>(id / group_width);
    const auto bit = id % group_width;
    if (bit >= sizeof(KAFFINITY) * 8) {
        return false;
    }
    target.Mask = KAFFINITY{1} << bit;
    return SetThreadGroupAffinity(GetCurrentThread(), &target, nullptr) != FALSE;
#else
    detail::NativeMask target{};
    CPU_SET(id % CPU_SETSIZE, &target[id / CPU_SETSIZE]);
    return sched_setaffinity(0, sizeof(target), target) == 0;
#endif
}

bool DesktopCoreGovernor::set_priority(Priority priority) noexcept {
    const bool background = priority == Priority::background;
#ifdef _WIN32
    const int value = background ? THREAD_PRIORITY_BELOW_NORMAL : THREAD_PRIORITY_NORMAL;
    return SetThreadPriority(GetCurrentThread(), value) != FALSE;
#else
    return setpriority(PRIO_PROCESS, 0, background ? 5 : 0) == 0;
#endif
}

} // namespace ecore
