#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <thread>

namespace jitter_canary {

struct ProbeConfig {
    std::chrono::milliseconds period{1};
    std::uint32_t window_size{100};
    std::uint64_t threshold_us{2500};
    std::uint32_t min_workers{1};
    std::uint32_t max_workers{8};
    std::uint32_t clean_windows{3};
};

struct Snapshot {
    std::uint64_t sample_count{};
    std::uint64_t last_jitter_us{};
    std::uint64_t p50_us{};
    std::uint64_t p95_us{};
    std::uint64_t p99_us{};
    std::uint32_t recommended_workers{};

    bool operator==(const Snapshot&) const = default;
};

// Subtract only when late. Unsigned subtraction also covers timestamps
// on opposite sides of the epoch without overflowing a signed duration.
[[nodiscard]] constexpr std::uint64_t oversleep_us(std::int64_t actual_wake_us,
                                                    std::int64_t target_wake_us) noexcept {
    return actual_wake_us > target_wake_us
        ? static_cast<std::uint64_t>(actual_wake_us) - static_cast<std::uint64_t>(target_wake_us)
        : 0;
}

class JitterCanaryProbe {
public:
    static constexpr std::uint32_t max_window_size = 1024;

    explicit JitterCanaryProbe(ProbeConfig config = {});
    ~JitterCanaryProbe();
    JitterCanaryProbe(const JitterCanaryProbe&) = delete;
    JitterCanaryProbe& operator=(const JitterCanaryProbe&) = delete;

    // Start resumes the current stream. Returns false if another writer owns it.
    [[nodiscard]] bool start();
    void stop() noexcept;

    // These operations require an idle probe. They fail immediately if busy.
    [[nodiscard]] bool inject_jitter(std::uint64_t jitter_us) noexcept;
    [[nodiscard]] bool reset() noexcept;

    [[nodiscard]] Snapshot snapshot() const noexcept {
        for (;;) {
            const auto generation = published_.load(std::memory_order_acquire);
            const auto& slot = slots_[generation & 1u];
            const Snapshot value{
                slot.sample_count.load(std::memory_order_acquire),
                slot.last_jitter_us.load(std::memory_order_acquire),
                slot.p50_us.load(std::memory_order_acquire),
                slot.p95_us.load(std::memory_order_acquire),
                slot.p99_us.load(std::memory_order_acquire),
                slot.recommended_workers.load(std::memory_order_acquire)
            };
            // A stalled writer leaves the published slot intact. If any
            // field came from later reuse, its acquire also sees the
            // intervening publication and forces this check to retry.
            if (generation == published_.load(std::memory_order_relaxed)) {
                return value;
            }
        }
    }

private:
    static_assert(std::atomic<std::uint64_t>::is_always_lock_free);
    static_assert(std::atomic<std::uint32_t>::is_always_lock_free);

    struct alignas(64) Slot {
        std::atomic<std::uint64_t> sample_count{};
        std::atomic<std::uint64_t> last_jitter_us{};
        std::atomic<std::uint64_t> p50_us{};
        std::atomic<std::uint64_t> p95_us{};
        std::atomic<std::uint64_t> p99_us{};
        std::atomic<std::uint32_t> recommended_workers{};
    };

    void run() noexcept;
    void record(std::uint64_t jitter_us) noexcept;
    void adjust_workers() noexcept;
    void publish() noexcept;
    void clear_history() noexcept;

    std::array<Slot, 2> slots_{};
    alignas(64) std::atomic<std::uint64_t> published_{};

    const ProbeConfig config_;
    std::mutex lifecycle_;
    std::thread timer_;
    std::atomic<bool> stopping_{false};
    std::atomic_flag writer_ = ATOMIC_FLAG_INIT;

    // Owned exclusively by the timer or by a successful manual writer.
    alignas(64) std::array<std::uint64_t, max_window_size> history_{};
    std::array<std::uint64_t, max_window_size> ordered_{};
    std::size_t next_{};
    std::size_t filled_{};
    std::uint32_t high_ticks_left_{};
    std::uint64_t clean_ticks_{};
    Snapshot current_{};
};

} // namespace jitter_canary
