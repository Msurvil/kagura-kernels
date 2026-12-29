#include <ecore/governor.hpp>

#include <algorithm>
#include <stdexcept>

namespace ecore {

DesktopCoreGovernor::DesktopCoreGovernor(const Topology& topology, GovernorConfig config)
    : config_(config) {
    if (config.recovery_samples == 0 || config.recovery_watermark.count() < 0 ||
        config.recovery_watermark >= config.jitter_watermark) {
        throw std::invalid_argument("invalid jitter thresholds or recovery interval");
    }

    const auto efficient = topology.efficiency_cores();
    active_ecores_ = efficient.size() - std::min(config.reserved_tail_ecores, efficient.size());
    cpus_.reserve(topology.logical_count());
    limits_.reserve(active_ecores_ + 1);

    const auto add_compute = [this](const Core& core) {
        for (const auto id : core.logical_cpus) {
            cpus_.push_back(id);
            compute_.set(id);
        }
    };
    for (const auto& core : topology.performance_cores()) {
        add_compute(core);
    }
    limits_.push_back(cpus_.size());
    for (const auto& core : efficient.first(active_ecores_)) {
        add_compute(core);
        limits_.push_back(cpus_.size());
    }
    for (const auto& core : efficient.subspan(active_ecores_)) {
        for (const auto id : core.logical_cpus) {
            desktop_.set(id);
        }
    }
    active_.store(cpus_.size());
}

void DesktopCoreGovernor::report_jitter(std::chrono::microseconds jitter) noexcept {
    auto current = active_.load();
    if (current == 0) {
        return;
    }

    if (jitter > config_.jitter_watermark) {
        quiet_samples_ = 0;
        if (active_ecores_ == 0) {
            return;
        }
        --active_ecores_;
    } else if (jitter.count() >= 0 && jitter <= config_.recovery_watermark &&
               active_ecores_ + 1 < limits_.size()) {
        if (++quiet_samples_ < config_.recovery_samples) {
            return;
        }
        quiet_samples_ = 0;
        ++active_ecores_;
    } else {
        quiet_samples_ = 0;
        return;
    }

    // A concurrent stop must win even if it arrived during this sample.
    const auto next = limits_[active_ecores_];
    if (active_.compare_exchange_strong(current, next) && next > current) {
        active_.notify_all();
    }
}

bool DesktopCoreGovernor::wait_until_active(std::size_t worker_idx) const noexcept {
    if (worker_idx >= cpus_.size()) {
        return false;
    }
    auto count = active_.load();
    while (count != 0 && worker_idx >= count) {
        active_.wait(count);
        count = active_.load();
    }
    return count != 0;
}

void DesktopCoreGovernor::stop() noexcept {
    active_.store(0);
    active_.notify_all();
}

} // namespace ecore
