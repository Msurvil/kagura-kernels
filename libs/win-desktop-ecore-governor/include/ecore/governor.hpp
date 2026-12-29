#pragma once

#include <ecore/topology.hpp>

#include <atomic>
#include <chrono>

namespace ecore {

using ComputeAffinityMask = CpuMask;
using DesktopReserveMask = CpuMask;

struct GovernorConfig {
    std::size_t reserved_tail_ecores = 4;
    std::chrono::microseconds jitter_watermark{2000};
    std::chrono::microseconds recovery_watermark{1000};
    std::size_t recovery_samples = 3;
};

enum class Priority { foreground, background };

class DesktopCoreGovernor {
public:
    explicit DesktopCoreGovernor(const Topology& topology, GovernorConfig config = {});

    // Permanent partition. Parking never changes either mask or a slot's CPU.
    [[nodiscard]] const ComputeAffinityMask& compute_mask() const noexcept { return compute_; }
    [[nodiscard]] const DesktopReserveMask& desktop_mask() const noexcept { return desktop_; }
    [[nodiscard]] std::span<const std::size_t> worker_cpus() const noexcept { return cpus_; }
    [[nodiscard]] std::size_t worker_count() const noexcept { return cpus_.size(); }
    [[nodiscard]] std::size_t active_worker_count() const noexcept { return active_.load(); }
    [[nodiscard]] bool worker_active(std::size_t worker_idx) const noexcept {
        return worker_idx < active_worker_count();
    }

    // Both native operations affect only the calling thread.
    [[nodiscard]] bool pin_worker(std::size_t worker_idx) const noexcept;
    [[nodiscard]] static bool set_priority(Priority priority) noexcept;

    // One probe writer. Workers can poll or wait between units of work.
    void report_jitter(std::chrono::microseconds jitter) noexcept;
    [[nodiscard]] bool wait_until_active(std::size_t worker_idx) const noexcept;
    void stop() noexcept; // Terminal. Wakes parked workers and prevents reactivation.

private:
    GovernorConfig config_;
    ComputeAffinityMask compute_;
    DesktopReserveMask desktop_;
    std::vector<std::size_t> cpus_;
    // limits_[k] counts all P threads plus the first k compute E-cores.
    std::vector<std::size_t> limits_;
    std::size_t active_ecores_ = 0;
    std::size_t quiet_samples_ = 0;
    std::atomic<std::size_t> active_{0};
};

} // namespace ecore
