// SPDX-License-Identifier: MIT
#pragma once

#include <adl/affinity.hpp>

namespace adl::detail {

std::error_code read_affinity(cpu_mask& result) noexcept;
std::error_code write_affinity(const cpu_mask& mask) noexcept;

} // namespace adl::detail
