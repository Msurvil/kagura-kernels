// SPDX-License-Identifier: MIT
#pragma once

#include <adl/affinity.hpp>
#include <filesystem>

namespace adl::detail {

// Keep the filesystem and the affinity snapshot injectable for sysfs tests.
topology read_sysfs(const std::filesystem::path& cpu_root, const cpu_mask& allowed);

} // namespace adl::detail
