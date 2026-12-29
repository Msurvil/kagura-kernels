#pragma once

#include <nvme/priority.hpp>

#include <array>
#include <cstdint>
#include <mutex>

namespace nvme {

struct BucketConfig {
    std::uint64_t bytes_per_second;
    std::uint64_t burst_bytes;
};

struct ThrottlerConfig {
    BucketConfig foreground{0, 0}; // unlimited
    BucketConfig background{2ULL << 30, 4ULL << 20};
    std::uint64_t max_bg_inflight_bytes = 4ULL << 20;
    std::uint32_t max_bg_qd = 32;
    std::uint64_t min_bg_floor_bytes = 64ULL << 10;
    std::uint64_t additive_increase_bytes = 64ULL << 10;
    std::uint64_t p99_watermark_us = 500;
    std::uint32_t samples_per_window = 100;
};

struct ThrottlerStats {
    std::uint64_t bg_inflight_bytes;
    std::uint32_t bg_qd;
    std::uint64_t bg_target_bytes; // AIMD limit for new admissions
    std::uint64_t bg_cap_bytes;    // includes still-draining work after a cut
    std::uint64_t last_p99_us;
    std::uint64_t completed_windows;
    bool bg_paused;

    bool operator==(const ThrottlerStats&) const = default;
};

// The controller is thread-safe. Use a common monotonic microsecond
// clock for all submissions and completions. The controller outlives its permits.
class IoPriorityThrottler {
public:
    static constexpr std::uint32_t max_window_samples = 1024;

    class Permit {
    public:
        Permit() noexcept = default;
        Permit(const Permit&) = delete;
        Permit& operator=(const Permit&) = delete;
        Permit(Permit&& other) noexcept;
        Permit& operator=(Permit&& other) noexcept;
        ~Permit() { cancel(); }

        [[nodiscard]] explicit operator bool() const noexcept { return owner_ != nullptr; }
        [[nodiscard]] std::uint64_t bytes() const noexcept { return bytes_; }
        void complete(std::uint64_t now_us) noexcept;
        // Release a reservation without recording latency. Tokens stay spent.
        void cancel() noexcept;

    private:
        friend class IoPriorityThrottler;
        Permit(IoPriorityThrottler* owner, Priority priority, std::uint64_t bytes,
               std::uint64_t start_us) noexcept;

        IoPriorityThrottler* owner_ = nullptr;
        Priority priority_ = Priority::foreground;
        std::uint64_t bytes_ = 0;
        std::uint64_t start_us_ = 0;
    };

    explicit IoPriorityThrottler(ThrottlerConfig config = {});

    // Exact admission. An empty permit means no bytes were reserved.
    [[nodiscard]] Permit try_acquire(Priority priority, std::uint64_t bytes,
                                     std::uint64_t now_us) noexcept;
    // For splittable prefetches, accept any positive prefix that fits.
    [[nodiscard]] Permit try_acquire_background_up_to(std::uint64_t bytes,
                                                      std::uint64_t now_us) noexcept;

    void pause_background() noexcept;
    void resume_background() noexcept;
    // Use for foreground reads that bypass try_acquire.
    void report_foreground_latency(std::uint64_t latency_us) noexcept;
    [[nodiscard]] ThrottlerStats stats() const noexcept;

private:
    struct Bucket {
        BucketConfig config;
        std::uint64_t tokens;
        std::uint64_t last_us = 0;
        std::uint64_t remainder = 0;

        explicit Bucket(BucketConfig settings) noexcept
            : config(settings), tokens(settings.burst_bytes) {}
        void refill(std::uint64_t now_us) noexcept;
    };

    Permit acquire_background(std::uint64_t bytes, std::uint64_t now_us,
                              bool allow_partial) noexcept;
    void release_background(std::uint64_t bytes) noexcept;

    const ThrottlerConfig config_;
    mutable std::mutex mutex_;
    Bucket foreground_;
    Bucket background_;
    std::uint64_t target_;
    std::uint64_t inflight_ = 0;
    std::uint32_t qd_ = 0;
    bool paused_ = false;

    // Descending top K. The nearest-rank P99 is at index floor(N / 100).
    std::array<std::uint64_t, max_window_samples / 100 + 1> largest_{};
    std::uint32_t samples_ = 0;
    std::uint64_t last_p99_ = 0;
    std::uint64_t windows_ = 0;
};

} // namespace nvme
