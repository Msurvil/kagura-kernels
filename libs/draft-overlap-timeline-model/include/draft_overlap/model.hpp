#pragma once

#include "draft_overlap/distribution.hpp"

namespace draft_overlap {

// Times in microseconds. The defaults are illustrative inputs.
struct Costs {
    double gpu_launch_us = 3.0;
    double gpu_per_hit_us = 2.0;
    double wddm_launch_us = 0.0;
    double wddm_sync_us = 0.0;
    double doorbell_us = 1.0;
    double vnni_per_miss_us = 24.0; // single-thread time
    std::size_t cpu_threads = 8;
    double h2d_setup_us = 1.5;
    double h2d_per_miss_us = 0.5;
};

struct Layer {
    std::size_t k_gpu;
    std::size_t k_cpu;
    double gpu_us;
    double cpu_us;

    [[nodiscard]] double overlap_us() const noexcept { return gpu_us > cpu_us ? gpu_us : cpu_us; }
    [[nodiscard]] double serial_us() const noexcept { return gpu_us + cpu_us; }
    [[nodiscard]] double exposed_cpu_us() const noexcept {
        return cpu_us > gpu_us ? cpu_us - gpu_us : 0.0;
    }
};

struct Metrics {
    double gpu_us = 0.0;
    double cpu_us = 0.0;
    double overlap_us = 0.0;
    double serial_us = 0.0;
    double exposed_cpu_us = 0.0;
    double exposure_probability = 0.0;
    bool fully_hidden = true;

    [[nodiscard]] double speedup() const noexcept {
        return overlap_us == 0.0 ? 1.0 : serial_us / overlap_us;
    }
};

struct Frontier {
    std::size_t min_gpu_hits;    // First split with CPU completion <= GPU completion
    double strict_hit_rate;     // No exposed CPU time anywhere in the support
    double balance_hit_rate;    // E[CPU] <= E[GPU]
    double tolerance_hit_rate;  // E[exposed CPU] <= tolerance * E[GPU]
};

class LayerModel {
public:
    explicit LayerModel(std::size_t active, Costs costs = {});

    [[nodiscard]] std::size_t active() const noexcept { return active_; }
    [[nodiscard]] Layer layer(std::size_t misses) const;
    [[nodiscard]] Metrics evaluate(const MissDistribution& distribution) const;
    [[nodiscard]] Metrics binomial(double hit_rate) const;
    [[nodiscard]] Frontier frontier(double tolerance = 0.01) const;

private:
    std::size_t active_;
    std::array<Layer, max_active + 1> layers_{};
};

} // namespace draft_overlap
