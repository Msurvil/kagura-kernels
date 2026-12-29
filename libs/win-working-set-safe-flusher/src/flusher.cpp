#include "wsf/flusher.hpp"

#include <stdexcept>

namespace wsf {

PressurePolicy::PressurePolicy(PolicyConfig config) : config_(config) {
    if (config.critical_bytes == 0 || config.critical_bytes >= config.low_bytes ||
        config.low_bytes >= config.recovery_bytes || config.cold_epochs == 0) {
        throw std::invalid_argument("expected 0 < critical < low < recovery and positive cold age");
    }
}

PolicyDecision PressurePolicy::decide(std::uint64_t free_bytes, std::uint64_t epoch) noexcept {
    if (epoch < last_sample_epoch_) {
        return {pressure_, Decision::StaleEpoch};
    }
    last_sample_epoch_ = epoch;
    if (free_bytes < config_.critical_bytes) {
        pressure_ = Pressure::Critical;
    } else if (free_bytes < config_.low_bytes ||
               (pressure_ != Pressure::Normal && free_bytes < config_.recovery_bytes)) {
        pressure_ = Pressure::Low;
    } else {
        pressure_ = Pressure::Normal;
        return {pressure_, Decision::Idle};
    }

    // Escalation can bypass a low-pressure scan's cooldown once. A bounce
    // through Normal never erases the previous admission time.
    const bool escalation = pressure_ == Pressure::Critical && last_scan_ == Pressure::Low;
    if (last_scan_ != Pressure::Normal && !escalation &&
        epoch - last_scan_epoch_ < config_.cooldown_epochs) {
        return {pressure_, Decision::Cooldown};
    }
    last_scan_ = pressure_;
    last_scan_epoch_ = epoch;
    return {pressure_, Decision::Scan};
}

TargetedFlusher::TargetedFlusher(RegionRegistry& registry, PolicyConfig config)
    : TargetedFlusher(registry, config, native_backend()) {}

TargetedFlusher::TargetedFlusher(RegionRegistry& registry, PolicyConfig config, Backend backend)
    : registry_(registry), policy_(config), backend_(backend) {
    if (!backend.apply) {
        throw std::invalid_argument("missing backend callback");
    }
}

ScanReport TargetedFlusher::poll(std::uint64_t free_bytes, std::uint64_t epoch) noexcept {
    using State = RegionRegistry::State;
    if (epoch < registry_.epoch_) {
        return {{policy_.pressure(), Decision::StaleEpoch}};
    }
    registry_.epoch_ = epoch;
    ScanReport report{policy_.decide(free_bytes, epoch)};
    if (report.policy.decision != Decision::Scan) {
        return report;
    }

    const bool critical = report.policy.pressure == Pressure::Critical;
    for (auto& slot : registry_.slots_) {
        const auto& region = slot.info;
        if (!region.base || !is_reclaimable(region.kind) || slot.state == State::Handled ||
            epoch - region.last_access < policy_.cold_epochs()) {
            continue;
        }

        Operation operation;
        if (region.kind == RegionClass::ColdMappedFile) {
            if (!critical && slot.state == State::Cooled) {
                continue;
            }
            operation = critical ? Operation::ReleaseFile : Operation::CoolFile;
        } else {
            if (!critical) {
                continue;
            }
            operation = Operation::DiscardScratch;
        }

        ++report.attempted;
        const auto result = backend_.apply(backend_.context, operation, region);
        if (!result.ok()) {
            ++report.failed;
            report.last_error = result;
            continue;
        }
        slot.state = critical ? State::Handled : State::Cooled;
        if (operation == Operation::DiscardScratch) {
            report.scratch_bytes_discarded += region.bytes;
        } else {
            report.file_bytes_processed += region.bytes;
        }
    }
    return report;
}

Result TargetedFlusher::prefetch(RegionId id, std::uint64_t epoch) noexcept {
    auto region = registry_.get(id);
    if (!region || region->kind != RegionClass::ColdMappedFile) {
        return {Status::Rejected};
    }
    // A request indicates imminent use even if the OS cannot honor the hint.
    if (!registry_.touch(id, epoch)) {
        return {Status::StaleEpoch};
    }
    region->last_access = epoch;
    return backend_.apply(backend_.context, Operation::PrefetchFile, *region);
}

} // namespace wsf
