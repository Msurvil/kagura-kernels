#pragma once

#include "wsf/region_registry.hpp"

namespace wsf {

[[nodiscard]] std::optional<std::uint64_t> host_free_bytes() noexcept;

struct PolicyConfig {
    std::uint64_t critical_bytes = 0;
    std::uint64_t low_bytes = 0;
    std::uint64_t recovery_bytes = 0;
    std::uint64_t cold_epochs = 4;
    std::uint64_t cooldown_epochs = 2;
};

enum class Pressure { Normal, Low, Critical };
enum class Decision { Idle, Scan, Cooldown, StaleEpoch };

struct PolicyDecision {
    Pressure pressure;
    Decision decision;
};

class PressurePolicy {
public:
    explicit PressurePolicy(PolicyConfig config);
    [[nodiscard]] PolicyDecision decide(std::uint64_t free_bytes, std::uint64_t epoch) noexcept;
    [[nodiscard]] Pressure pressure() const noexcept { return pressure_; }
    [[nodiscard]] std::uint64_t cold_epochs() const noexcept { return config_.cold_epochs; }

private:
    PolicyConfig config_;
    Pressure pressure_ = Pressure::Normal;
    Pressure last_scan_ = Pressure::Normal;
    std::uint64_t last_sample_epoch_ = 0;
    std::uint64_t last_scan_epoch_ = 0;
};

enum class Operation { CoolFile, ReleaseFile, DiscardScratch, PrefetchFile };
enum class Status { Success, Rejected, StaleEpoch, Unsupported, SystemError };

struct Result {
    Status status = Status::Success;
    std::uint32_t system_error = 0;
    [[nodiscard]] bool ok() const noexcept { return status == Status::Success; }
};

// Synchronous, non-reentrant callback. The context must outlive the flusher.
struct Backend {
    void* context = nullptr;
    Result (*apply)(void* context, Operation operation, RegionInfo region) noexcept = nullptr;
};

struct ScanReport {
    PolicyDecision policy;
    std::size_t attempted = 0;
    std::size_t failed = 0;
    std::size_t file_bytes_processed = 0;
    std::size_t scratch_bytes_discarded = 0;
    Result last_error{};
};

class TargetedFlusher {
public:
    TargetedFlusher(RegionRegistry& registry, PolicyConfig config);
    TargetedFlusher(RegionRegistry& registry, PolicyConfig config, Backend backend);
    TargetedFlusher(const TargetedFlusher&) = delete;
    TargetedFlusher& operator=(const TargetedFlusher&) = delete;

    [[nodiscard]] ScanReport poll(std::uint64_t free_bytes, std::uint64_t epoch) noexcept;
    [[nodiscard]] Result prefetch(RegionId id, std::uint64_t epoch) noexcept;

private:
    static Backend native_backend() noexcept;

    RegionRegistry& registry_;
    PressurePolicy policy_;
    Backend backend_;
};

} // namespace wsf
