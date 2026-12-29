// SPDX-License-Identifier: MIT
#pragma once

#include <adl/task_steal.hpp>

#include <algorithm>
#include <atomic>
#include <cstdint>

namespace adl::detail {

// A dispatch only removes items. Keeping both endpoints in a single atomic
// modification order resolves the last-item race without a separate fence.
// Publication and reuse of the entire range are synchronized by the pool.
class alignas(64) RangeDeque {
    static_assert(std::atomic<std::uint64_t>::is_always_lock_free);
    std::atomic<std::uint64_t> bounds_{0};

    static constexpr std::uint64_t pack(std::uint32_t first, std::uint32_t last) noexcept {
        return (std::uint64_t{last} << 32) | first;
    }

    template<bool Tail>
    bool take(std::uint32_t& index) noexcept {
        auto old = bounds_.load(std::memory_order_relaxed);
        for (;;) {
            const auto first = static_cast<std::uint32_t>(old);
            const auto last = static_cast<std::uint32_t>(old >> 32);
            if (first == last) return false;
            const auto next = Tail ? pack(first, last - 1) : pack(first + 1, last);
            if (bounds_.compare_exchange_weak(old, next, std::memory_order_relaxed)) {
                index = Tail ? last - 1 : first;
                return true;
            }
        }
    }

public:
    void reset(std::uint32_t first, std::uint32_t last) noexcept {
        bounds_.store(pack(first, last), std::memory_order_relaxed);
    }

    bool pop(std::uint32_t& index) noexcept { return take<false>(index); }
    bool steal(std::uint32_t& index) noexcept { return take<true>(index); }
};

static_assert(sizeof(RangeDeque) == 64);

struct Sample {
    double units = 0;
    double ns = 0;

    void add(const WorkerStats& stats) noexcept {
        units += stats.work_units;
        ns += static_cast<double>(stats.busy.count());
    }
};

inline constexpr double min_ratio = 1.0 / 16;
inline constexpr double max_ratio = 16;

inline double update_ratio(double previous, double alpha, Sample p, Sample e) noexcept {
    if (!p.units || !e.units || !p.ns || !e.ns || alpha == 0) return previous;
    const double observed = (p.units / p.ns) / (e.units / e.ns);
    const double bounded = std::clamp(observed, min_ratio, max_ratio);
    return previous + alpha * (bounded - previous);
}

} // namespace adl::detail
