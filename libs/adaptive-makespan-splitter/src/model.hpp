// SPDX-License-Identifier: MIT
#pragma once

#include "makespan/splitter.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>

namespace makespan::detail {

inline constexpr double infinity = std::numeric_limits<double>::infinity();

inline bool nonnegative(double x) noexcept {
    return x >= 0.0 && std::isfinite(x);
}

// Leave headroom for the sum of all three paths over 32-bit residency counts.
inline double checked_time(double us) {
    if (!(us <= std::numeric_limits<double>::max() / 1e11)) {
        throw std::overflow_error("Layer service time out of range");
    }
    return us;
}

inline double duration(double size, double rate) {
    return rate == 0.0 ? infinity : checked_time(size / rate);
}

struct Service {
    double cpu;
    double h2d;
    double disk;
    double gpu_cold;
    double gpu_base;

    explicit Service(const Layer& layer) {
        const auto bw = layer.bandwidth;
        if (!nonnegative(bw.cpu_gbps) || !nonnegative(bw.pcie_gbps) ||
            !nonnegative(bw.nvme_gbps) || !nonnegative(layer.cpu_launch_us) ||
            !nonnegative(layer.gpu_launch_us) || !nonnegative(layer.gpu_compute_us_per_expert) ||
            !(layer.h2d_overlap_factor >= 0.0 && layer.h2d_overlap_factor <= 1.0) ||
            (layer.cold() && !layer.expert_bytes)) {
            throw std::invalid_argument("Invalid layer size, bandwidth, launch, compute or overlap");
        }

        const double size = static_cast<double>(layer.expert_bytes) / 1000.0;
        cpu = duration(size, bw.cpu_gbps);
        h2d = duration(size, bw.pcie_gbps);
        disk = duration(size, bw.nvme_gbps);
        const double compute = checked_time(layer.gpu_compute_us_per_expert);
        gpu_cold = bw.pcie_gbps == 0.0 ? infinity
            : compute + h2d * (1.0 - layer.h2d_overlap_factor);
        gpu_base = checked_time(layer.gpu_launch_us) + layer.vram_hits * compute;
        checked_time(layer.cpu_launch_us);
    }
};

} // namespace makespan::detail
