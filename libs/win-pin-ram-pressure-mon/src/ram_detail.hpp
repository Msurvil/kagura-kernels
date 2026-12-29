#pragma once

#include "pin_mon/host_ram_sampler.hpp"

#include <string_view>

namespace pin_mon::detail {

// The conversions are independent of the platform so fixtures can exercise both.
std::optional<HostRamSample> parse_meminfo(std::string_view text,
                                           std::uint64_t tracked_pins) noexcept;

std::optional<HostRamSample> from_memory_status(std::uint64_t total_phys,
                                                std::uint64_t avail_phys,
                                                std::uint64_t total_page_file,
                                                std::uint64_t avail_page_file,
                                                std::uint64_t tracked_pins) noexcept;

} // namespace pin_mon::detail
