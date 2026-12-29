#include <rate_limiter/rate_limiter.hpp>

#include <algorithm>
#include <numeric>
#include <stdexcept>

namespace rate_limiter {
namespace {
static_assert(std::atomic<std::uint64_t>::is_always_lock_free,
              "Rate limiters require lock-free 64-bit atomics");
constexpr Decision granted{true, 0};
constexpr Decision invalid{false, Decision::never};
constexpr auto relaxed = std::memory_order_relaxed;

// Each slot contains a 32-bit window index, one sealed bit and a 31-bit count.
constexpr std::uint64_t sealed = std::uint64_t{1} << 31;
constexpr std::uint64_t count_mask = sealed - 1;

// floor(window * a / b) without a wide intermediate. Here a <= b <= 2^31 - 1.
Nanoseconds fraction(Nanoseconds window, std::uint64_t a, std::uint64_t b) noexcept {
    return (window / b) * a + (window % b) * a / b;
}
} // namespace

detail::BucketMath::BucketMath(BucketConfig config) : burst_(config.burst) {
    if (!burst_ || !config.refill_tokens || !config.period_ns) {
        throw std::invalid_argument("Bucket capacity, refill amount and period must be positive");
    }
    const auto divisor = std::gcd(config.refill_tokens, config.period_ns);
    ticks_per_ns_ = config.refill_tokens / divisor;
    ticks_per_token_ = config.period_ns / divisor;
    if (burst_ > (Decision::never - 1) / ticks_per_token_) {
        throw std::invalid_argument("Bucket capacity exceeds the virtual time range");
    }
    depth_ = burst_ * ticks_per_token_;
    max_time_ = (Decision::never - depth_) / ticks_per_ns_;
}

Decision detail::BucketMath::debit(std::uint64_t& deadline, std::uint64_t cost,
                                  Nanoseconds now_ns) const noexcept {
    if (cost > burst_ || now_ns > max_time_) {
        return invalid;
    }
    if (!cost) {
        return granted;
    }
    // The deadline is when a full bucket will next be available. One tick is
    // 1/ticks_per_ns_ nanoseconds, so repeated debits never round the rate.
    const auto now = now_ns * ticks_per_ns_;
    const auto base = std::max(deadline, now);
    const auto debt = base - now;
    const auto charge = cost * ticks_per_token_;
    if (debt > depth_ - charge) {
        const auto missing = debt - (depth_ - charge);
        return {false, 1 + (missing - 1) / ticks_per_ns_};
    }
    deadline = base + charge;
    return granted;
}

void detail::BucketMath::credit(std::uint64_t& deadline, std::uint64_t amount,
                               Nanoseconds now_ns) const noexcept {
    if (now_ns > max_time_) {
        return;
    }
    const auto now = now_ns * ticks_per_ns_;
    if (deadline > now) {
        const auto credit = std::min(amount, burst_) * ticks_per_token_;
        deadline -= std::min(credit, deadline - now);
    }
}

Decision AtomicTokenBucket::try_acquire(std::uint64_t cost, Nanoseconds now_ns) noexcept {
    auto observed = deadline_.load(relaxed);
    for (;;) {
        auto proposed = observed;
        const auto result = math_.debit(proposed, cost, now_ns);
        if (!result.allowed || proposed == observed ||
            deadline_.compare_exchange_weak(observed, proposed, relaxed)) {
            return result;
        }
    }
}

void AtomicTokenBucket::refund(std::uint64_t unused_tokens, Nanoseconds now_ns) noexcept {
    auto observed = deadline_.load(relaxed);
    for (;;) {
        auto proposed = observed;
        math_.credit(proposed, unused_tokens, now_ns);
        if (proposed == observed || deadline_.compare_exchange_weak(observed, proposed, relaxed)) {
            return;
        }
    }
}

AtomicSlidingWindowCounter::AtomicSlidingWindowCounter(std::uint32_t limit, Nanoseconds window_ns)
    : limit_(limit), window_(window_ns) {
    if (!limit || limit > count_mask || !window_ns || window_ns > (Decision::never - 1) / 2) {
        throw std::invalid_argument("Invalid sliding window limit or duration");
    }
}

Decision AtomicSlidingWindowCounter::try_acquire(std::uint64_t cost, Nanoseconds now_ns) noexcept {
    const auto index = now_ns / window_;
    if (cost > limit_ || index > (std::numeric_limits<std::uint32_t>::max)()) {
        return invalid;
    }
    if (!cost) {
        return granted;
    }

    // Seal the previous counter before admitting into this window. A late
    // writer can no longer increase the history used by a successful debit.
    std::uint64_t previous = 0;
    if (index != 0) {
        auto& prior = windows_[(index - 1) & 1];
        auto word = prior.load(relaxed);
        for (;;) {
            const auto tag = word >> 32;
            if (tag > index - 1) {
                return invalid;
            }
            previous = tag == index - 1 ? word & count_mask : 0;
            const auto frozen = ((index - 1) << 32) | sealed | previous;
            if (word == frozen || prior.compare_exchange_weak(word, frozen, relaxed)) {
                break;
            }
        }
    }

    auto& current = windows_[index & 1];
    auto word = current.load(relaxed);
    const auto remaining = window_ - now_ns % window_;
    for (;;) {
        const auto tag = word >> 32;
        if (tag > index || (tag == index && (word & sealed))) {
            return invalid;
        }
        const auto count = tag == index ? word & count_mask : 0;
        const auto room = limit_ - cost;
        if (count > room) {
            // Even if all history expired, this window alone is too full.
            return {false, remaining + (window_ - fraction(window_, room, count))};
        }
        if (previous > room - count) {
            const auto available_at = fraction(window_, room - count, previous);
            if (remaining > available_at) {
                return {false, remaining - available_at};
            }
        }
        const auto next = (index << 32) | (count + cost);
        if (current.compare_exchange_weak(word, next, relaxed)) {
            return granted;
        }
    }
}
} // namespace rate_limiter
