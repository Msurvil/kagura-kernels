// SPDX-License-Identifier: MIT
#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace doorbell {

// A single producer owns the slot until publication. Reuse requires an ack.
struct alignas(64) DoorbellSlot {
    std::atomic<std::uint64_t> seq{0};
    std::atomic<std::uint64_t> payload{0};
    std::array<std::byte, 48> reserved{};

    void publish(std::uint64_t sequence, std::uint64_t value) noexcept {
        payload.store(value, std::memory_order_relaxed);
        seq.store(sequence, std::memory_order_release);
    }
};

// CUDA writes the two native, naturally aligned words directly.
static_assert(std::atomic<std::uint64_t>::is_always_lock_free);
static_assert(sizeof(std::atomic<std::uint64_t>) == sizeof(std::uint64_t));
static_assert(std::is_standard_layout_v<DoorbellSlot>);
static_assert(sizeof(DoorbellSlot) == 64 && alignof(DoorbellSlot) == 64);
static_assert(offsetof(DoorbellSlot, seq) == 0 && offsetof(DoorbellSlot, payload) == 8);

// Serial number arithmetic. Live sequence distances must be below half a cycle.
[[nodiscard]] constexpr bool reached(std::uint64_t observed, std::uint64_t target) noexcept {
    return observed - target < (std::uint64_t{1} << 63);
}

enum class WaitStatus { Ready, Timeout, ProbeError, ProtocolError };
enum class ProbeResult { Pending, Complete, Error };

struct WaitHooks {
    using Callback = ProbeResult (*)(void*) noexcept;
    void* context = nullptr;
    Callback probe_fn = nullptr;
    // Optional, called at most once after the polling budget. May block indefinitely.
    Callback block_fn = nullptr;
};

struct WaitConfig {
    std::uint64_t hot_spin_us = 5;
    std::uint64_t tpause_us = 50; // Absolute end of stage 2, measured from entry.
    std::uint32_t tpause_cycles = 512;
    std::uint32_t probe_interval_us = 25;
    std::uint32_t sleep_us = 0; // Zero selects yield.
    bool enable_waitpkg = true;
};

struct LatencySummary {
    std::uint64_t count{}, p50_ns{}, p95_ns{}, p99_ns{}, max_ns{};
};

// Exact through 63 ns, then 32 equal-width bins per power of two.
class LatencyHistogram {
public:
    void record(std::uint64_t ns) noexcept;
    [[nodiscard]] LatencySummary summary() const noexcept;
    void reset() noexcept;

private:
    [[nodiscard]] std::uint64_t percentile(unsigned percent) const noexcept;
    std::array<std::uint64_t, 60 * 32> bins_{};
    std::uint64_t count_{}, max_{};
};

struct Diagnostics {
    LatencySummary latency{};
    std::uint64_t stage1_hits{}, stage2_hits{}, stage3_hits{}, stage4_hits{};
    std::uint64_t stage2_entries{}, stage3_entries{}, stage4_entries{};
    std::uint64_t probes{}, blocks{}, timeouts{}, errors{};
};

[[nodiscard]] bool waitpkg_supported() noexcept;

// Single-consumer object. Keep the slot, hook context and any event alive throughout.
class AdaptiveWaiter {
public:
    explicit AdaptiveWaiter(const DoorbellSlot& slot, WaitConfig config = {},
                            WaitHooks hooks = {}) noexcept;
    [[nodiscard]] WaitStatus wait_until(std::uint64_t target_seq,
                                        std::uint64_t timeout_us) noexcept;
    [[nodiscard]] bool uses_waitpkg() const noexcept { return waitpkg_; }
    [[nodiscard]] Diagnostics diagnostics() const noexcept;
    void reset_diagnostics() noexcept;

private:
    const DoorbellSlot& slot_;
    WaitConfig config_;
    WaitHooks hooks_;
    bool waitpkg_;
    LatencyHistogram histogram_;
    Diagnostics counters_;
};

} // namespace doorbell
