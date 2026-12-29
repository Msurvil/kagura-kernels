#include "prefill_split/solver.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace prefill_split {
namespace {

bool positive(double value) noexcept {
    return value > 0.0 && std::isfinite(value);
}

bool valid(const Hardware& hw) noexcept {
    return positive(hw.ddr_gbps) && positive(hw.cpu_gbps) && positive(hw.pcie_gbps)
        && positive(hw.gpu_gbps) && positive(hw.cpu_tflops) && positive(hw.gpu_tflops)
        && positive(hw.bytes_per_weight) && hw.quantum_ns > 0;
}

bool estimate(const Expert& expert, const Hardware& hw, Cost& result) noexcept {
    const double bytes = static_cast<double>(expert.weight_bytes);
    const double flops = (2.0 * expert.tokens * bytes) / hw.bytes_per_weight;
    const double cpu_compute = flops / hw.cpu_tflops / 1000.0;
    const double gpu_compute = flops / hw.gpu_tflops / 1000.0;
    const double cpu_memory = bytes / std::min(hw.cpu_gbps, hw.ddr_gbps);
    const double gpu_memory = bytes / hw.gpu_gbps;
    const double copy = bytes / std::min(hw.pcie_gbps, hw.ddr_gbps);
    if (!positive(cpu_compute) || !positive(gpu_compute) || !positive(cpu_memory)
        || !positive(gpu_memory) || !positive(copy)) {
        return false;
    }
    const double cpu = std::max(cpu_memory, cpu_compute);
    const double gpu = std::max(gpu_memory, gpu_compute);
    const double cpu_ticks = std::ceil(cpu / hw.quantum_ns);
    const double gpu_ticks = std::ceil((copy + gpu) / hw.quantum_ns);
    constexpr double limit = std::numeric_limits<std::uint32_t>::max();
    if (!(cpu_ticks >= 1 && cpu_ticks <= limit && gpu_ticks >= 1 && gpu_ticks <= limit)) {
        return false;
    }
    result = {expert, cpu, copy, gpu, static_cast<std::uint32_t>(cpu_ticks),
              static_cast<std::uint32_t>(gpu_ticks)};
    return true;
}

} // namespace

Layer::Layer(std::span<const Expert> active_ram, Hardware hardware) noexcept
    : hardware_(hardware) {
    if (!valid(hardware)) {
        status_ = Status::invalid_hardware;
        return;
    }
    if (active_ram.size() > max_experts) {
        status_ = Status::too_many_experts;
        return;
    }
    std::size_t used = 0;
    for (const Expert& expert : active_ram) {
        if (expert.tokens == 0 || expert.tokens > max_tokens || expert.weight_bytes == 0) {
            status_ = Status::invalid_expert;
            return;
        }
        if (expert.weight_bytes > std::numeric_limits<std::uint64_t>::max() - total_bytes_
            || !estimate(expert, hardware_, costs_[used])) {
            status_ = Status::cost_overflow;
            return;
        }
        total_bytes_ += expert.weight_bytes;
        all_gpu_ticks_ += costs_[used].gpu_ticks;
        ++used;
    }
    std::sort(costs_.data(), costs_.data() + used, [](const Cost& a, const Cost& b) {
        return a.expert.id < b.expert.id;
    });
    for (std::size_t i = 1; i < used; ++i) {
        if (costs_[i - 1].expert.id == costs_[i].expert.id) {
            status_ = Status::duplicate_id;
            return;
        }
    }
    count_ = used;
}

} // namespace prefill_split
