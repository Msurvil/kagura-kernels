#include "prefill_h2d/cost_model.hpp"

#include <algorithm>
#include <cmath>

namespace prefill_h2d {

bool DmaCostModel::valid() const noexcept {
    return t_submit_us >= 0.0 && std::isfinite(t_submit_us) &&
           pcie_gbps > 0.0 && std::isfinite(pcie_gbps * 1000.0) &&
           std::isfinite(submit_bytes());
}

double DmaCostModel::submit_bytes() const noexcept {
    return t_submit_us * (pcie_gbps * 1000.0);
}

double DmaCostModel::transfer_time_us(std::uint64_t dma_count,
                                      std::uint64_t dma_bytes) const noexcept {
    return static_cast<double>(dma_count) * t_submit_us +
           static_cast<double>(dma_bytes) / (pcie_gbps * 1000.0);
}

std::uint64_t DmaCostModel::optimal_gap_bytes(std::uint64_t max_gap_bytes) const noexcept {
    if (!valid()) {
        return 0;
    }
    const double limit = submit_bytes();
    if (limit >= 0x1p64) {
        return max_gap_bytes;
    }
    return (std::min)(max_gap_bytes, static_cast<std::uint64_t>(limit));
}

}  // namespace prefill_h2d
