#include <pcie_moe/simulation.hpp>

#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace pcie_moe::sim {
namespace {

bool nonnegative(double x) noexcept {
    return std::isfinite(x) && x >= 0.0;
}

bool positive(double x) noexcept {
    return std::isfinite(x) && x > 0.0;
}

void validate(const Hardware& h) {
    if (!positive(h.rates.pcie_gbps) || !positive(h.rates.cpu_moe_gbps) ||
        !positive(h.rates.gpu_compute_gbps) || !positive(h.nvme_gbps) ||
        !nonnegative(h.nvme_latency_ns) || !nonnegative(h.cpu_launch_ns) ||
        !nonnegative(h.copy_launch_ns) || !nonnegative(h.gpu_launch_ns)) {
        throw std::invalid_argument("Invalid simulated hardware");
    }
}

Timings timeline(const Layer& layer, double alpha) noexcept {
    const auto& [w, h] = layer;
    const double bytes = static_cast<double>(w.bytes_per_expert);
    const double ram = bytes * w.ram_hits;
    const double local = bytes * w.vram_hits;
    const double disk = bytes * w.nvme_misses;
    const double remote = (1.0 - alpha) * ram;
    Timings t;
    t.cpu_active_ns = alpha * ram / h.rates.cpu_moe_gbps;
    t.cpu_lane_ns = t.cpu_active_ns > 0.0 ? h.cpu_launch_ns + t.cpu_active_ns : 0.0;
    t.h2d_active_ns = (remote + disk) / h.rates.pcie_gbps;
    t.gpu_active_ns = (local + remote + disk) / h.rates.gpu_compute_gbps;

    // Resource clocks advance directly to completion events. VRAM work can
    // run while the copy engine starts and NVMe reads the first tiles.
    double copy_done = 0.0;
    double gpu_done = local > 0.0 ? h.gpu_launch_ns + local / h.rates.gpu_compute_gbps : 0.0;
    const auto stream = [&](double size, int tiles, double ready, double read_ns) {
        if (size == 0.0) {
            return;
        }
        const double copy_ns = h.copy_launch_ns + size / tiles / h.rates.pcie_gbps;
        const double kernel_ns = h.gpu_launch_ns + size / tiles / h.rates.gpu_compute_gbps;
        for (int i = 1; i <= tiles; ++i) {
            const double arrived = ready + i * (read_ns / tiles);
            copy_done = std::max(copy_done, arrived) + copy_ns;
            gpu_done = std::max(gpu_done, copy_done) + kernel_ns;
        }
    };
    stream(remote, 8, 0.0, 0.0);
    stream(disk, 4, h.nvme_latency_ns, disk / h.nvme_gbps);
    t.gpu_lane_ns = gpu_done;
    return t;
}

} // namespace

Layer fixture(Scenario scenario, std::size_t round, std::size_t layer) {
    if (layer >= layer_count) {
        throw std::out_of_range("Invalid simulated layer");
    }
    const auto i = static_cast<std::uint32_t>(layer);
    Layer result;
    result.work = {6 + (i * 5) % 7, (i * 3) % 5 / 2, 2 + (i * 7) % 10,
                   (4ULL + 4ULL * (i % 4)) * 1024 * 1024};
    const bool disturbed = onset <= round && round < recovery;
    const bool dma = disturbed && (scenario == Scenario::dma || scenario == Scenario::combined);
    const bool thermal = disturbed && (scenario == Scenario::thermal || scenario == Scenario::combined);
    const double ghz = thermal ? 4.6 : 5.2;
    auto& h = result.hardware;
    h.rates.pcie_gbps = (dma ? 14.0 : 25.0) * (0.96 + 0.02 * (i % 5));
    h.rates.cpu_moe_gbps = (18.0 + (i * 3) % 6) * ghz / 5.2;
    h.rates.gpu_compute_gbps = (i % 6 == 1 ? 44.0 : 140.0) + (i * 11) % 23;
    h.nvme_gbps = 6.6 + 0.2 * (i % 5);
    h.cpu_launch_ns += 3'000.0 * (i % 4);
    return result;
}

Timings execute(const Layer& layer, double alpha) {
    validate(layer.hardware);
    if (!(alpha >= 0.0 && alpha <= 1.0)) {
        throw std::invalid_argument("CPU fraction outside [0,1]");
    }
    return timeline(layer, alpha);
}

Optimum oracle(const Layer& layer) {
    validate(layer.hardware);
    // The CPU completion time is nondecreasing and the GPU completion time
    // nonincreasing. Check both endpoints for zero-work launch discontinuities.
    Optimum best{0.0, timeline(layer, 0.0).makespan_ns()};
    const auto consider = [&](double alpha) {
        const Timings times = timeline(layer, alpha);
        if (times.makespan_ns() < best.makespan_ns) {
            best = {alpha, times.makespan_ns()};
        }
        return times;
    };
    consider(1.0);
    double low = 0.0;
    double high = 1.0;
    for (int step = 0; step < 56; ++step) {
        const double mid = std::midpoint(low, high);
        const auto times = consider(mid);
        if (times.gpu_lane_ns > times.cpu_lane_ns) {
            low = mid;
        } else {
            high = mid;
        }
    }
    return best;
}

Timings noisy(Timings t, std::uint32_t seed, double amplitude) {
    if (!(amplitude >= 0.0 && amplitude < 1.0)) {
        throw std::invalid_argument("Invalid relative noise amplitude");
    }
    const auto jitter = [&]() {
        seed = 1664525U * seed + 1013904223U;
        const double unit = static_cast<double>(seed) / 4294967296.0;
        return 1.0 + (2.0 * unit - 1.0) * amplitude;
    };
    t.gpu_lane_ns *= jitter();
    t.cpu_lane_ns *= jitter();
    t.h2d_active_ns *= jitter();
    t.cpu_active_ns *= jitter();
    t.gpu_active_ns *= jitter();
    return t;
}

} // namespace pcie_moe::sim
