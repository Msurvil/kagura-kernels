#pragma once

#include <ecore/topology.hpp>

#include <filesystem>
#include <sched.h>

namespace ecore::detail {

// A fixed number of native CPU sets keeps sparse high IDs addressable on the
// pinning path without a dynamic CPU set allocation.
using NativeMask = cpu_set_t[(max_logical_cpus + CPU_SETSIZE - 1) / CPU_SETSIZE];

Topology read_sysfs(const std::filesystem::path& root, const CpuMask& allowed);

} // namespace ecore::detail
