#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <limits>
#include <list>
#include <mutex>
#include <optional>
#include <unordered_map>

namespace rate_limiter {

using Nanoseconds = std::uint64_t;
inline constexpr Nanoseconds second = 1'000'000'000;
inline constexpr Nanoseconds minute = 60 * second;

struct Decision {
    static constexpr Nanoseconds never = (std::numeric_limits<Nanoseconds>::max)();
    bool allowed;
    Nanoseconds retry_after_ns;
};

// Refill at exactly refill_tokens / period_ns, starting full.
struct BucketConfig {
    std::uint64_t burst;
    std::uint64_t refill_tokens;
    Nanoseconds period_ns;
};

namespace detail {
class BucketMath {
public:
    explicit BucketMath(BucketConfig config);
    [[nodiscard]] Nanoseconds max_time_ns() const noexcept { return max_time_; }
    // Only change the proposed deadline on success.
    Decision debit(std::uint64_t& deadline, std::uint64_t cost, Nanoseconds now_ns) const noexcept;
    void credit(std::uint64_t& deadline, std::uint64_t amount, Nanoseconds now_ns) const noexcept;

private:
    std::uint64_t burst_;
    std::uint64_t ticks_per_ns_;
    std::uint64_t ticks_per_token_;
    std::uint64_t depth_;
    Nanoseconds max_time_;
};
} // namespace detail

class AtomicTokenBucket {
public:
    explicit AtomicTokenBucket(BucketConfig config) : math_(config) {}
    [[nodiscard]] Decision try_acquire(std::uint64_t cost, Nanoseconds now_ns) noexcept;
    void refund(std::uint64_t unused_tokens, Nanoseconds now_ns) noexcept;
    [[nodiscard]] Nanoseconds max_time_ns() const noexcept { return math_.max_time_ns(); }

private:
    detail::BucketMath math_;
    std::atomic<std::uint64_t> deadline_{0};
};

// Estimates rolling usage as current + previous * remaining_fraction.
class AtomicSlidingWindowCounter {
public:
    AtomicSlidingWindowCounter(std::uint32_t limit, Nanoseconds window_ns);
    [[nodiscard]] Decision try_acquire(std::uint64_t cost, Nanoseconds now_ns) noexcept;

private:
    std::uint32_t limit_;
    Nanoseconds window_;
    std::array<std::atomic<std::uint64_t>, 2> windows_{};
};

class DualRateLimiter {
public:
    DualRateLimiter(std::uint64_t rpm, std::uint64_t tpm);
    DualRateLimiter(BucketConfig requests, BucketConfig tokens);
    ~DualRateLimiter();

    [[nodiscard]] Decision try_acquire(std::uint64_t estimated_tokens, Nanoseconds now_ns);
    // Refund the unused portion of a successful estimate once. RPM stays charged.
    void refund(std::uint64_t unused_tokens, Nanoseconds now_ns);
    [[nodiscard]] Nanoseconds max_time_ns() const noexcept;

private:
    struct Balances {
        std::uint64_t requests = 0;
        std::uint64_t tokens = 0;
        bool operator==(const Balances&) const = default;
    };
    struct Slot {
        std::atomic<std::uint64_t> refs{0};
        Balances balances;
        Slot* next = nullptr;
    };

    Slot* reserve_slot();
    Decision update(std::uint64_t tokens, Nanoseconds now_ns, bool refunding);

    detail::BucketMath requests_;
    detail::BucketMath tokens_;
    std::array<Slot, 5> slots_{};
    std::atomic<Slot*> overflow_{nullptr};
    std::atomic<Slot*> current_{&slots_[0]};
};

using TenantId = std::uint64_t;

struct Request {
    TenantId tenant_id;
    std::uint64_t request_id;
    std::uint32_t estimated_tokens;
};

struct Dispatch {
    Request request;
    Nanoseconds wait_ns;
};

struct QueueLimits {
    std::size_t max_pending;
    std::size_t max_per_tenant;
    std::uint32_t quantum;
};

struct QueueStats {
    std::size_t pending = 0;
    std::size_t active_tenants = 0;
    std::uint64_t rejected = 0;
    std::uint64_t dispatched = 0;
    Nanoseconds total_wait_ns = 0;
    Nanoseconds max_wait_ns = 0;
};

class DrrFairQueue {
public:
    using Weights = std::unordered_map<TenantId, std::uint32_t>;
    explicit DrrFairQueue(QueueLimits limits, Weights weights = {});

    [[nodiscard]] bool enqueue(Request request, Nanoseconds now_ns);
    [[nodiscard]] std::optional<Dispatch> try_dequeue(Nanoseconds now_ns);
    [[nodiscard]] QueueStats stats() const;

private:
    struct Pending {
        Request request;
        Nanoseconds arrival;
    };
    struct Tenant {
        std::deque<Pending> fifo;
        std::uint64_t quantum = 0;
        std::uint64_t deficit = 0;
    };

    QueueLimits limits_;
    Weights weights_;
    mutable std::mutex mutex_;
    std::unordered_map<TenantId, Tenant> tenants_;
    std::list<TenantId> active_;
    bool continuing_visit_ = false;
    QueueStats stats_;
};

} // namespace rate_limiter
