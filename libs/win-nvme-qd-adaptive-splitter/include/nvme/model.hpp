#pragma once

#include "nvme/controller.hpp"

namespace nvme {

// Synthetic steady-state service curves. No clock, device, or random state.
class NvmeModel {
public:
    // Logical contiguous extent at a given active queue depth (1..24).
    [[nodiscard]] static double bandwidth(std::uint64_t extent_bytes, unsigned depth) noexcept;
    // Empty plans return {0, 0}. Time is weighted by actual commands and bytes.
    [[nodiscard]] static Measurement measure(const ReadPlan& plan) noexcept;
};

} // namespace nvme
