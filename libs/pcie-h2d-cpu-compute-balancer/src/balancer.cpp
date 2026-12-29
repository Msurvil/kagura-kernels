#include <pcie_moe/balancer.hpp>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace pcie_moe {
namespace {

bool valid_rate(double x) noexcept {
    return std::isfinite(x) && x > 0.0;
}

void check_rates(Rates r) {
    if (!valid_rate(r.pcie_gbps) || !valid_rate(r.cpu_moe_gbps) ||
        !valid_rate(r.gpu_compute_gbps)) {
        throw std::invalid_argument("Rates must be finite and positive");
    }
}

bool movable(Workload w) noexcept {
    return w.ram_hits != 0 && w.bytes_per_expert != 0;
}

// Evaluate cpu / (cpu + other) without overflowing the sum.
double cpu_fraction(double cpu, double other) noexcept {
    if (cpu >= other) {
        return 1.0 / (1.0 + other / cpu);
    }
    const double ratio = cpu / other;
    return ratio / (1.0 + ratio);
}

double roofline(Workload w, Rates r) noexcept {
    if (!movable(w)) {
        return 0.0;
    }
    const double ram = w.ram_hits;
    const double host = ram + w.nvme_misses;
    const double copy = (host / ram) * cpu_fraction(r.cpu_moe_gbps, r.pcie_gbps);
    const double compute = ((host + w.vram_hits) / ram) *
                           cpu_fraction(r.cpu_moe_gbps, r.gpu_compute_gbps);
    return std::min(1.0, std::max(copy, compute));
}

bool valid_time(double t) noexcept {
    return std::isfinite(t) && t >= 0.0;
}

void update_rate(double& rate, double bytes, double active_ns, double weight) noexcept {
    if (active_ns > 0.0 && bytes > 0.0) {
        const double sample = bytes / active_ns;
        if (valid_rate(sample)) {
            rate = std::lerp(rate, sample, weight);
        }
    }
}

struct Limits {
    double low;
    double high;
};

Limits limits(double alpha, double step) noexcept {
    return {std::max(0.0, alpha - step), std::min(1.0, alpha + step)};
}

} // namespace

double feed_forward(Workload work, Rates rates) {
    check_rates(rates);
    return roofline(work, rates);
}

SplitBalancer::SplitBalancer(Rates initial, Tuning tuning) : tuning_(tuning) {
    check_rates(initial);
    if (!(tuning.ewma_weight > 0.0 && tuning.ewma_weight <= 1.0 &&
          tuning.kp >= 0.0 && tuning.kp <= 1.0 && tuning.ki >= 0.0 && tuning.ki <= 1.0 &&
          tuning.max_step > 0.0 && tuning.max_step <= 1.0 &&
          tuning.deadband >= 0.0 && tuning.deadband < 0.5)) {
        throw std::invalid_argument("Invalid controller tuning");
    }
    for (auto& layer : layers_) {
        layer.rates = initial;
    }
}

const LayerState& SplitBalancer::state(std::size_t layer) const {
    return layers_.at(layer);
}

Decision SplitBalancer::decide(std::size_t layer, Workload work) const {
    const auto& s = state(layer);
    const double ff = roofline(work, s.rates);
    if (!movable(work) || !movable(s.last_work)) {
        return {ff, ff};
    }
    const bool same = work == s.last_work;
    if (same && s.holding) {
        return {ff, s.last_alpha};
    }
    const auto range = limits(s.last_alpha, tuning_.max_step);
    const double target = ff + s.integral + (same ? s.proportional : 0.0);
    return {ff, std::clamp(target, range.low, range.high)};
}

bool SplitBalancer::observe(std::size_t layer, Workload work, double alpha,
                            Timings t) noexcept {
    if (layer >= layer_count || !(alpha >= 0.0 && alpha <= 1.0) ||
        !valid_time(t.gpu_lane_ns) || !valid_time(t.cpu_lane_ns) ||
        !valid_time(t.h2d_active_ns) || !valid_time(t.cpu_active_ns) ||
        !valid_time(t.gpu_active_ns)) {
        return false;
    }

    auto& s = layers_[layer];
    const double bytes = static_cast<double>(work.bytes_per_expert);
    const double ram = work.ram_hits * bytes;
    const double copy = (1.0 - alpha) * ram + work.nvme_misses * bytes;
    const double compute = copy + work.vram_hits * bytes;
    auto& r = s.rates;
    const double previous_ff = roofline(work, r);
    update_rate(r.pcie_gbps, copy, t.h2d_active_ns, tuning_.ewma_weight);
    update_rate(r.cpu_moe_gbps, alpha * ram, t.cpu_active_ns, tuning_.ewma_weight);
    update_rate(r.gpu_compute_gbps, compute, t.gpu_active_ns, tuning_.ewma_weight);

    const bool held = s.holding && work == s.last_work;
    s.last_work = work;
    s.last_alpha = alpha;
    s.slack_ns = t.gpu_lane_ns - t.cpu_lane_ns;
    s.proportional = 0.0;
    s.holding = false;
    if (!movable(work)) {
        s.integral = 0.0;
        return true;
    }
    const double ff = roofline(work, r);
    const double band = tuning_.deadband * (held ? 2.0 : 1.0);
    if (std::abs(s.slack_ns) <= band * t.makespan_ns()) {
        // Track the held output as the rates move, so releasing the hold
        // cannot reapply the accumulated feed-forward displacement.
        if (tuning_.ki > 0.0) {
            s.integral = alpha - ff;
        }
        s.holding = true;
        return true;
    }

    // Convert time error to a fraction using the local roofline slope.
    const double gpu_rate = copy / r.pcie_gbps >= compute / r.gpu_compute_gbps
                                ? r.pcie_gbps : r.gpu_compute_gbps;
    const double slope = ram / r.cpu_moe_gbps + ram / gpu_rate;
    const double error = std::clamp(s.slack_ns / slope, -1.0, 1.0);
    s.proportional = tuning_.kp * error;

    // Integrate only into available actuator headroom. Always allow unwinding,
    // including when slew limiting alone puts the target outside the range.
    const auto range = limits(alpha, tuning_.max_step);
    const double target = ff + s.proportional + s.integral;
    const double low = std::min({0.0, -s.integral, range.low - target});
    const double high = std::max({0.0, -s.integral, range.high - target});
    // The new rate samples have already moved the feed-forward split.
    // Integrate only the error left after that change.
    const double residual = error - (ff - previous_ff);
    const double increment = std::clamp(tuning_.ki * residual, low, high);
    s.integral = std::clamp(s.integral + increment, -1.0, 1.0);
    return true;
}

} // namespace pcie_moe
