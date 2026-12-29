#include "nvme_telemetry/ring.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace nvme_telemetry {
namespace {

// Keep the last ticket even when empty to reject late publishers after a lap.
// A busy tag grants exclusive access to the ordinary 64-byte payload.
constexpr std::uint64_t busy = 1;
constexpr std::uint64_t ready = 2;
constexpr std::uint64_t state_mask = 3;
constexpr auto max_ticket = (std::numeric_limits<std::uint64_t>::max)() >> 2;

} // namespace

IoTelemetryRing::IoTelemetryRing(std::size_t capacity, OverflowPolicy policy)
    : capacity_(capacity), policy_(policy) {
    if (capacity == 0) {
        throw std::invalid_argument("ring capacity must be positive");
    }
    records_ = std::make_unique<IoRequestRecord[]>(capacity);
    tags_ = std::make_unique<Tag[]>(capacity);
}

bool IoTelemetryRing::try_push(const IoRequestRecord& record) noexcept {
    const auto ticket = next_.fetch_add(1, std::memory_order_relaxed);
    const auto index = (ticket - 1) % capacity_;
    auto& tag = tags_[index];
    auto prior = tag.load(std::memory_order_relaxed);
    const auto state = prior & state_mask;
    const auto version = ticket << 2;
    if (ticket > max_ticket || (prior >> 2) >= ticket || state == busy ||
        (state == ready && policy_ == OverflowPolicy::drop_newest) ||
        !tag.compare_exchange_strong(prior, version | busy, std::memory_order_acquire,
                                     std::memory_order_relaxed)) {
        dropped_.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    records_[index] = record;
    tag.store(version | ready, std::memory_order_release);
    if (state == ready) {
        overwritten_.fetch_add(1, std::memory_order_relaxed);
    }
    return true;
}

std::vector<IoRequestRecord> IoTelemetryRing::collect(bool consume) const {
    std::vector<std::uint64_t> published;
    published.reserve(capacity_);
    for (std::size_t i = 0; i < capacity_; ++i) {
        const auto tag = tags_[i].load(std::memory_order_relaxed);
        if ((tag & state_mask) == ready) {
            published.push_back(tag);
        }
    }
    std::sort(published.begin(), published.end());

    std::vector<IoRequestRecord> result;
    result.reserve(published.size());
    for (auto expected : published) {
        const auto index = ((expected >> 2) - 1) % capacity_;
        const auto version = expected & ~state_mask;
        auto& tag = tags_[index];
        if (tag.compare_exchange_strong(expected, version | busy, std::memory_order_acquire,
                                        std::memory_order_relaxed)) {
            result.push_back(records_[index]);
            tag.store(consume ? version : expected, std::memory_order_release);
        }
    }
    return result;
}

std::vector<IoRequestRecord> IoTelemetryRing::snapshot() const {
    return collect(false);
}

std::vector<IoRequestRecord> IoTelemetryRing::drain() {
    return collect(true);
}

} // namespace nvme_telemetry
