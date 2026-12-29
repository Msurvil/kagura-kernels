// SPDX-License-Identifier: MIT
#include "makespan/simulator.hpp"
#include "model.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace makespan {

Events simulate_layer(const Layer& actual, Count k_cpu) {
    if (k_cpu > actual.cold()) {
        throw std::out_of_range("CPU assignment exceeds cold expert count");
    }
    const detail::Service t(actual);
    const Count cpu_ram = std::min<Count>(k_cpu, actual.ram_hits);
    const Count gpu_ram = actual.ram_hits - cpu_ram;
    const Count gpu_count = actual.cold() - k_cpu;
    const Count gpu_reads = gpu_count - gpu_ram;
    const auto sample = [&](Count count, double cost) -> Sample {
        if (!count) {
            return {};
        }
        if (actual.expert_bytes > std::numeric_limits<std::uint64_t>::max() / count) {
            throw std::overflow_error("Simulated byte counter overflow");
        }
        return {count * actual.expert_bytes, static_cast<double>(count) * cost};
    };
    const Observations observations{sample(k_cpu, t.cpu), sample(gpu_count, t.h2d),
                                    sample(actual.nvme_misses, t.disk)};

    // At t=0 both workers launch and the drive starts reading. Batch the
    // ready work, then advance each worker's clock at each release event.
    double gpu = actual.vram_hits || gpu_count ? t.gpu_base : 0.0;
    double cpu = k_cpu ? actual.cpu_launch_us : 0.0;
    if (gpu_ram) {
        gpu += static_cast<double>(gpu_ram) * t.gpu_cold;
    }
    if (cpu_ram) {
        cpu += static_cast<double>(cpu_ram) * t.cpu;
    }
    for (Count j = 1; j <= actual.nvme_misses; ++j) {
        const double release = static_cast<double>(j) * t.disk;
        if (j <= gpu_reads) {
            gpu = std::max(gpu, release) + t.gpu_cold;
        } else {
            cpu = std::max(cpu, release) + t.cpu;
        }
    }
    return {gpu, cpu, std::max(gpu, cpu), observations};
}

double simulate_static_round(std::span<const Layer> layers, double pct) {
    double total = 0.0;
    for (const auto& layer : layers) {
        total += simulate_layer(layer, count_for_pct(layer.cold(), pct)).makespan_us;
    }
    return total;
}

double simulate_optimal_round(std::span<const Layer> layers) {
    double total = 0.0;
    for (const auto& layer : layers) {
        total += simulate_layer(layer, solve_layer_split(layer).k_cpu).makespan_us;
    }
    return total;
}

OnlineSimulator::OnlineSimulator(Bandwidth priors, double alpha, double deadband)
    : estimator_(priors, alpha), initial_(deadband) {}

double OnlineSimulator::simulate_round(std::span<const Layer> actual) {
    history_.resize(actual.size(), initial_);
    double total = 0.0;
    for (std::size_t i = 0; i < actual.size(); ++i) {
        // The current service rates are revealed only through completed work.
        Layer prediction = actual[i];
        prediction.bandwidth = estimator_.estimate();
        const auto split = history_[i].choose(prediction);
        const auto event = simulate_layer(actual[i], split.k_cpu);
        total += event.makespan_us;
        estimator_.observe(event.observed);
    }
    return total;
}

} // namespace makespan
