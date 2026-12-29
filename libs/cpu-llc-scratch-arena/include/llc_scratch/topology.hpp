#pragma once

#include <compare>
#include <cstdint>
#include <vector>

namespace llc_scratch {

// Opaque topology labels. A core is identified by the pair (l3, core).
struct CoreLocation {
    std::uint32_t l3;
    std::uint32_t core;

    friend bool operator==(CoreLocation, CoreLocation) = default;
    friend auto operator<=>(CoreLocation, CoreLocation) = default;
};

// Startup only. Returns at least one location, sorted by domain, then core.
[[nodiscard]] std::vector<CoreLocation> detect_cores();

} // namespace llc_scratch
