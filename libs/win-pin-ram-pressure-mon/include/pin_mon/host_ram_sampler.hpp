#pragma once

#include <cstdint>
#include <optional>
#include <span>

namespace pin_mon {

// All gauges are in bytes. OS observations never transfer ownership of a pin.
struct HostRamSample {
    std::uint64_t total_phys{};
    std::uint64_t avail_phys{};
    std::uint64_t commit_limit{};
    std::uint64_t commit_used{};
    std::uint64_t pinned_bytes{};

    bool operator==(const HostRamSample&) const = default;
};

class HostRamSampler {
public:
    // tracked_pins supplies the pin gauge when the OS has no locked-byte count.
    [[nodiscard]] std::optional<HostRamSample>
    sample(std::uint64_t tracked_pins = 0) const noexcept;
};

// Borrows a trace. The caller owns its storage and advances it from one thread.
class MockRamSampler {
public:
    explicit MockRamSampler(std::span<const HostRamSample> trace) noexcept
        : remaining_(trace) {}

    [[nodiscard]] std::optional<HostRamSample> sample(std::uint64_t = 0) noexcept {
        if (remaining_.empty()) {
            return std::nullopt;
        }
        const auto next = remaining_.front();
        remaining_ = remaining_.subspan(1);
        return next;
    }

private:
    std::span<const HostRamSample> remaining_;
};

} // namespace pin_mon
