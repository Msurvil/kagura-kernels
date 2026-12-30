#include "prom_metrics/recent.hpp"

#include <algorithm>
#include <stdexcept>

namespace prom_metrics {
namespace {

static_assert(std::atomic<std::int64_t>::is_always_lock_free);

std::int64_t millis(RecentRing::Clock::time_point time) noexcept {
    return std::chrono::duration_cast<std::chrono::milliseconds>(time.time_since_epoch()).count();
}

} // namespace

RecentRing::RecentRing(std::size_t capacity, std::chrono::milliseconds window)
    : capacity_(capacity), window_(window), slots_(std::make_unique<Slot[]>(capacity)) {
    if (capacity == 0 || window.count() <= 0) {
        throw std::invalid_argument("Ring capacity and window must be positive");
    }
}

void RecentRing::note_loss(std::int64_t time) noexcept {
    auto previous = lost_through_.load();
    while (previous < time && !lost_through_.compare_exchange_weak(previous, time)) {
    }
}

bool RecentRing::observe(std::uint64_t value, Clock::time_point now) noexcept {
    const auto time = millis(now);
    const auto ticket = next_.fetch_add(1);
    auto& slot = slots_[ticket % capacity_];
    // Odd stamps reserve the slot. An older writer cannot overwrite a newer
    // generation. Sequential consistency also orders the reader's two checks.
    const auto writing = ticket * 2 + 1;
    auto previous = slot.stamp.load();
    if ((previous & 1) || previous >= writing ||
        !slot.stamp.compare_exchange_strong(previous, writing)) {
        note_loss(time);
        return false;
    }
    if (previous != 0) {
        note_loss(slot.time.load());
    }
    slot.time.store(time);
    slot.value.store(value);
    slot.stamp.store(writing + 1);
    return true;
}

RecentSummary RecentRing::summary(Clock::time_point now) const {
    RecentSummary result;
    const auto end = next_.load();
    const auto begin = end > capacity_ ? end - capacity_ : 0;
    const auto current = millis(now);
    const auto in_window = [&](std::int64_t time) {
        const auto age = static_cast<std::uint64_t>(current) - static_cast<std::uint64_t>(time);
        return time <= current && age < static_cast<std::uint64_t>(window_.count());
    };

    std::vector<std::uint64_t> values;
    values.reserve(static_cast<std::size_t>(end - begin));
    for (auto ticket = begin; ticket < end; ++ticket) {
        const auto& slot = slots_[ticket % capacity_];
        const auto expected = ticket * 2 + 2;
        if (slot.stamp.load() != expected) {
            result.complete = false;
            continue;
        }
        const auto time = slot.time.load();
        const auto value = slot.value.load();
        if (slot.stamp.load() != expected) {
            result.complete = false;
        } else if (in_window(time)) {
            values.push_back(value);
        }
    }
    const auto loss = lost_through_.load();
    if (loss > current || in_window(loss)) {
        result.complete = false;
    }

    result.count = values.size();
    result.per_second = static_cast<double>(result.count) * 1000.0 /
                        static_cast<double>(window_.count());
    if (!values.empty()) {
        std::sort(values.begin(), values.end());
        const auto percentile = [&](std::size_t p) {
            const auto n = values.size();
            const auto rank = (n / 100) * p + ((n % 100) * p + 99) / 100;
            return values[rank - 1];
        };
        result.p50 = percentile(50);
        result.p90 = percentile(90);
        result.p95 = percentile(95);
        result.p99 = percentile(99);
    }
    return result;
}

} // namespace prom_metrics
