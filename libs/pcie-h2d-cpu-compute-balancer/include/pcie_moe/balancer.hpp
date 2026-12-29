#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace pcie_moe {

inline constexpr std::size_t layer_count = 40;

struct Workload {
    std::uint32_t ram_hits{};
    std::uint32_t nvme_misses{};
    std::uint32_t vram_hits{};
    std::uint64_t bytes_per_expert{};

    bool operator==(const Workload&) const = default;
};

// Decimal GB/s, numerically equal to bytes/ns.
struct Rates {
    double pcie_gbps = 25.0;
    double cpu_moe_gbps = 20.0;
    double gpu_compute_gbps = 160.0;
};

struct Timings {
    double gpu_lane_ns{};
    double cpu_lane_ns{};
    // Service times exclude waits and launches. Zero omits a rate sample.
    double h2d_active_ns{};
    double cpu_active_ns{};
    double gpu_active_ns{};

    [[nodiscard]] double makespan_ns() const noexcept {
        return gpu_lane_ns > cpu_lane_ns ? gpu_lane_ns : cpu_lane_ns;
    }
};

struct Tuning {
    double ewma_weight = 0.65;
    double kp = 0.08;
    double ki = 0.8;
    double max_step = 0.16;
    double deadband = 0.006; // Fraction of measured makespan.
};

struct Decision {
    double alpha_ff{};
    double alpha_pi{}; // Fraction of RAM work to execute on the CPU.
};

struct LayerState {
    Rates rates{};
    double slack_ns{};
    double integral{};
    double proportional{};
    double last_alpha{};
    Workload last_work{};
    bool holding{};
};

// Ideal overlapping copy and compute. Rates must be finite and positive.
[[nodiscard]] double feed_forward(Workload work, Rates rates);

class SplitBalancer {
public:
    explicit SplitBalancer(Rates initial = {}, Tuning tuning = {});

    // Reads are idempotent. Bad indices throw std::out_of_range.
    [[nodiscard]] Decision decide(std::size_t layer, Workload work) const;
    [[nodiscard]] const LayerState& state(std::size_t layer) const;

    // Supply the actual CPU fraction after any rounding by the executor.
    // Invalid observations return false and leave the entire state unchanged.
    [[nodiscard]] bool observe(std::size_t layer, Workload work, double alpha,
                               Timings measured) noexcept;

private:
    std::array<LayerState, layer_count> layers_{};
    Tuning tuning_;
};

} // namespace pcie_moe
