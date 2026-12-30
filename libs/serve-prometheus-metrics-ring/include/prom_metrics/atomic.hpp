#pragma once

#include <atomic>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace prom_metrics {

inline constexpr std::size_t cache_line = 64;
static_assert(std::atomic<std::uint64_t>::is_always_lock_free);
static_assert(std::atomic<double>::is_always_lock_free);

class alignas(cache_line) AtomicCounter {
public:
    // An increment which would overflow leaves the counter unchanged.
    bool inc(std::uint64_t amount = 1) noexcept;
    template<std::signed_integral T> bool inc(T amount) noexcept {
        return amount >= 0 && inc(static_cast<std::uint64_t>(amount));
    }
    template<std::floating_point T> bool inc(T) = delete;
    std::uint64_t value() const noexcept { return value_.load(std::memory_order_relaxed); }

private:
    std::atomic<std::uint64_t> value_{0};
};

class alignas(cache_line) AtomicGauge {
public:
    void set(double value) noexcept { value_.store(value, std::memory_order_relaxed); }
    void add(double delta) noexcept { value_.fetch_add(delta, std::memory_order_relaxed); }
    double value() const noexcept { return value_.load(std::memory_order_relaxed); }

private:
    std::atomic<double> value_{0.0};
};

struct HistogramSnapshot {
    std::vector<std::uint64_t> cumulative; // Includes the final +Inf bucket.
    std::uint64_t sum;
    std::uint64_t count;
};

class alignas(cache_line) AtomicHistogram {
public:
    explicit AtomicHistogram(std::vector<std::uint64_t> upper_bounds);

    // Observations and boundaries are expressed in the same unsigned integer ticks.
    bool observe(std::uint64_t ticks) noexcept;
    template<std::signed_integral T> bool observe(T ticks) noexcept {
        return ticks >= 0 && observe(static_cast<std::uint64_t>(ticks));
    }
    template<std::floating_point T> bool observe(T) = delete;
    std::span<const std::uint64_t> bounds() const noexcept { return bounds_; }
    std::uint64_t sum() const noexcept { return sum_.load(std::memory_order_relaxed); }
    std::uint64_t count() const noexcept { return count_.load(std::memory_order_acquire); }
    HistogramSnapshot snapshot() const;

    // Visit the finite buckets in order, then read count() for +Inf.
    template<class Visitor>
    void visit_finite(Visitor&& visit) const {
        std::uint64_t cumulative = 0;
        for (std::size_t i = 0; i < bounds_.size(); ++i) {
            cumulative += bins_[i].hits.load(std::memory_order_acquire);
            visit(bounds_[i], cumulative);
        }
    }

private:
    struct alignas(cache_line) Bin {
        std::atomic<std::uint64_t> hits{0};
    };
    const std::vector<std::uint64_t> bounds_;
    const std::unique_ptr<Bin[]> bins_;
    alignas(cache_line) std::atomic<std::uint64_t> sum_{0};
    std::atomic<std::uint64_t> count_{0};
};

} // namespace prom_metrics
