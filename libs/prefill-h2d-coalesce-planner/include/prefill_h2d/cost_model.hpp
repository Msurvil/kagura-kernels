#pragma once

#include <cstdint>

namespace prefill_h2d {

struct DmaCostModel {
    double t_submit_us{10.0};
    double pcie_gbps{24.0};  // Decimal GB/s, or 1,000 bytes/us per GB/s.

    [[nodiscard]] bool valid() const noexcept;
    [[nodiscard]] double submit_bytes() const noexcept;
    [[nodiscard]] double transfer_time_us(std::uint64_t dma_count,
                                          std::uint64_t dma_bytes) const noexcept;

    // Largest whole-byte gap worth paying for to eliminate one submission.
    // The planner further restricts this to whole pages and optimizes under the cap.
    [[nodiscard]] std::uint64_t optimal_gap_bytes(std::uint64_t max_gap_bytes) const noexcept;
};

}  // namespace prefill_h2d
