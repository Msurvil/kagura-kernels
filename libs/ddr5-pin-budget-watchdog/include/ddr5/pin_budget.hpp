#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>

namespace ddr5 {

using Bytes = std::uint64_t;
inline constexpr Bytes gib = Bytes{1} << 30;

struct MemorySample {
    Bytes total_bytes{};
    Bytes available_bytes{}; // Physical memory available without swapping.
    [[nodiscard]] constexpr bool valid() const noexcept {
        return total_bytes != 0 && available_bytes <= total_bytes;
    }
};

class MemoryProbe {
public:
    virtual ~MemoryProbe() = default;
    // Return {} if the OS cannot supply a trustworthy snapshot.
    [[nodiscard]] virtual MemorySample sample() noexcept = 0;
};

class SystemProbe final : public MemoryProbe {
public:
    [[nodiscard]] MemorySample sample() noexcept override;
};

class MockProbe final : public MemoryProbe {
public:
    explicit MockProbe(MemorySample initial = {}) noexcept : value_(initial) {}
    void set(MemorySample value) noexcept;
    [[nodiscard]] MemorySample sample() noexcept override;

private:
    std::mutex mutex_;
    MemorySample value_;
};

struct Limits {
    double max_pinned_ratio{0.25};
    double min_free_ram_gib{1.0};
    double hysteresis_gib{0.0625};
    std::chrono::milliseconds max_sample_age{1000}; // Zero disables expiry.
};

enum class Tier { denied, pinned, pageable }; // Pageable is Tier-2.5.

enum class Reason {
    none,
    invalid_size,
    accounting_overflow,
    probe_failed,
    sample_expired,
    free_floor,
    pin_limit,
    hysteresis,
    lock_failed,
    allocation_failed
};

struct Decision {
    Tier tier{Tier::denied};
    Reason reason{Reason::none};
};

struct Stats {
    MemorySample memory{};
    Bytes pin_limit_bytes{};
    Bytes min_free_bytes{};
    Bytes pinned_bytes{};
    Bytes pageable_bytes{};
    std::uint64_t pinned_leases{};
    std::uint64_t pageable_leases{};
    bool sample_valid{};
    bool under_pressure{};
};

namespace detail {
struct State;
}

// A reservation for an externally managed allocation. May outlive the watchdog.
class Lease {
public:
    Lease() noexcept = default;
    ~Lease();
    Lease(const Lease&) = delete;
    Lease& operator=(const Lease&) = delete;
    Lease(Lease&& other) noexcept;
    Lease& operator=(Lease&& other) noexcept;

    [[nodiscard]] explicit operator bool() const noexcept { return bytes_ != 0; }
    [[nodiscard]] Bytes bytes() const noexcept { return bytes_; }
    [[nodiscard]] Decision decision() const noexcept { return decision_; }

    // Report a failed external pin operation without losing the RAM reservation.
    void downgrade() noexcept;
    void reset() noexcept;

private:
    friend class Watchdog;
    Lease(std::shared_ptr<detail::State> state, Bytes bytes, Decision decision) noexcept;
    std::shared_ptr<detail::State> state_;
    Bytes bytes_{};
    Decision decision_{};
};

// Optional OS-backed storage. The lease covers the full page-rounded mapping.
class Buffer {
public:
    Buffer() noexcept = default;
    ~Buffer();
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    Buffer(Buffer&& other) noexcept;
    Buffer& operator=(Buffer&& other) noexcept;

    [[nodiscard]] explicit operator bool() const noexcept { return data_ != nullptr; }
    [[nodiscard]] std::byte* data() noexcept { return data_; }
    [[nodiscard]] const std::byte* data() const noexcept { return data_; }
    [[nodiscard]] std::size_t size() const noexcept { return size_; }
    [[nodiscard]] Bytes charged_bytes() const noexcept { return lease_.bytes(); }
    [[nodiscard]] Decision decision() const noexcept { return lease_.decision(); }
    void reset() noexcept;

private:
    friend class Watchdog;
    Buffer(std::byte* data, std::size_t size, Lease lease) noexcept;
    Lease lease_;
    std::byte* data_{};
    std::size_t size_{};
};

class Watchdog {
public:
    // Constructors take the first sample. Invalid limits throw std::invalid_argument.
    explicit Watchdog(Limits limits = {});
    // The caller owns the probe and keeps it alive for the watchdog's lifetime.
    Watchdog(MemoryProbe& probe, Limits limits = {});

    // Poll on a control thread. A failed sample invalidates the previous one.
    [[nodiscard]] bool refresh() noexcept;
    [[nodiscard]] Stats stats() const noexcept;

    // Cached operations. Supply the actual footprint including allocator rounding.
    // A check is advisory. Only acquire atomically decides and charges the lease.
    [[nodiscard]] Decision check(Bytes bytes) const noexcept;
    [[nodiscard]] Lease acquire(Bytes bytes) noexcept;

    // Refresh, charge, map and try to lock. Deny unsafe RAM commitments even
    // when the corresponding external policy would suggest pageable storage.
    [[nodiscard]] Buffer allocate(std::size_t bytes) noexcept;

private:
    [[nodiscard]] Lease reserve(Bytes bytes, bool require_ram) noexcept;
    MemoryProbe& probe_;
    std::mutex refresh_mutex_;
    std::shared_ptr<detail::State> state_;
};

} // namespace ddr5
