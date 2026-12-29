#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>
#include <span>

namespace ngram {

using Tick = std::uint64_t;

namespace detail {
// Odd values identify a pending operation. The next even value publishes it.
// A slot advances the same timeline through all three kinds of work.
struct Fence {
    std::atomic<std::uint64_t> phase{0};
    Tick due{};
    bool scheduled{};
};
} // namespace detail

class SyncBackend;
class TwoLayerPrefetchRing;

// Non-owning. The ring and its backend must outlive all uses of an event.
class Event {
public:
    Event() noexcept = default;
    [[nodiscard]] bool ready() const noexcept;
    [[nodiscard]] bool wait() const noexcept;
    // Only the simulator accepts a nonzero delay. Exactly one signal wins.
    [[nodiscard]] bool signal(Tick delay = 0) const noexcept;

private:
    friend class SyncBackend;
    friend class TwoLayerPrefetchRing;
    Event(SyncBackend& backend, detail::Fence& fence, std::uint64_t ticket) noexcept
        : backend_(&backend), fence_(&fence), ticket_(ticket) {}

    SyncBackend* backend_{};
    detail::Fence* fence_{};
    std::uint64_t ticket_{};
};

struct HostIoEvent final : Event { using Event::Event; };
struct DeviceStageEvent final : Event { using Event::Event; };
struct ComputeDoneEvent final : Event { using Event::Event; };

class SyncBackend {
public:
    virtual ~SyncBackend() = default;
    [[nodiscard]] virtual Tick now() const noexcept = 0;

    // False for an empty set, a foreign event, or no possible simulated progress.
    [[nodiscard]] bool wait_any(std::span<const Event> events) noexcept;

protected:
    friend class Event;
    static detail::Fence& fence(const Event& e) noexcept { return *e.fence_; }
    static std::uint64_t ticket(const Event& e) noexcept { return e.ticket_; }

    virtual bool publish(const Event&, Tick delay) noexcept = 0;
    virtual bool test(const Event&) const noexcept = 0;
    virtual bool wait_some(std::span<const Event>) noexcept = 0;
};

// Monotonic nanoseconds. Signaling and polling use lock-free atomics.
// Only an idle waiter parks, via the platform's C++20 atomic wait facility.
class CpuBackend final : public SyncBackend {
public:
    [[nodiscard]] Tick now() const noexcept override;

private:
    bool publish(const Event&, Tick) noexcept override;
    bool test(const Event&) const noexcept override;
    bool wait_some(std::span<const Event>) noexcept override;

    std::atomic<std::uint64_t> changes_{0};
    const std::chrono::steady_clock::time_point start_{std::chrono::steady_clock::now()};
};

// Single-threaded virtual time. Events carry deadlines, so scheduling and
// advancing time need neither a priority queue nor a background thread.
class SimBackend final : public SyncBackend {
public:
    [[nodiscard]] Tick now() const noexcept override { return clock_; }
    [[nodiscard]] bool advance(Tick delta) noexcept;

private:
    bool publish(const Event&, Tick) noexcept override;
    bool test(const Event&) const noexcept override;
    bool wait_some(std::span<const Event>) noexcept override;

    Tick clock_{};
};

} // namespace ngram
