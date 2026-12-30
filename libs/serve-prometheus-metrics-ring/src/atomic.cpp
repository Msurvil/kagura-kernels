#include "prom_metrics/atomic.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>

namespace prom_metrics {
namespace {

bool try_add(std::atomic<std::uint64_t>& target, std::uint64_t amount,
             std::memory_order order) noexcept {
    auto previous = target.load(std::memory_order_relaxed);
    do {
        if (amount > std::numeric_limits<std::uint64_t>::max() - previous) {
            return false;
        }
    } while (!target.compare_exchange_weak(previous, previous + amount, order,
                                            std::memory_order_relaxed));
    return true;
}

} // namespace

bool AtomicCounter::inc(std::uint64_t amount) noexcept {
    return try_add(value_, amount, std::memory_order_relaxed);
}

AtomicHistogram::AtomicHistogram(std::vector<std::uint64_t> upper_bounds)
    : bounds_(std::move(upper_bounds)), bins_(std::make_unique<Bin[]>(bounds_.size())) {
    for (std::size_t i = 1; i < bounds_.size(); ++i) {
        if (bounds_[i - 1] >= bounds_[i]) {
            throw std::invalid_argument("Histogram bounds must be strictly increasing");
        }
    }
}

bool AtomicHistogram::observe(std::uint64_t ticks) noexcept {
    const auto bin = std::lower_bound(bounds_.begin(), bounds_.end(), ticks);
    if (!try_add(sum_, ticks, std::memory_order_relaxed)) {
        return false;
    }
    if (!try_add(count_, 1, std::memory_order_release)) {
        sum_.fetch_sub(ticks, std::memory_order_relaxed);
        return false;
    }
    // Publishing the bin last ensures a reader that saw this hit also sees
    // its contribution to count. A scrape can safely use count for +Inf.
    if (bin != bounds_.end()) {
        bins_[static_cast<std::size_t>(bin - bounds_.begin())].hits.fetch_add(
            1, std::memory_order_release);
    }
    return true;
}

HistogramSnapshot AtomicHistogram::snapshot() const {
    HistogramSnapshot result{};
    result.cumulative.reserve(bounds_.size() + 1);
    visit_finite([&result](auto, auto cumulative) { result.cumulative.push_back(cumulative); });
    result.count = count();
    result.cumulative.push_back(result.count);
    result.sum = sum();
    return result;
}

} // namespace prom_metrics
