#include <rate_limiter/rate_limiter.hpp>

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace rate_limiter {
namespace {
std::uint64_t charge(const Request& request) noexcept {
    return std::max(std::uint32_t{1}, request.estimated_tokens);
}
} // namespace

DrrFairQueue::DrrFairQueue(QueueLimits limits, Weights weights)
    : limits_(limits), weights_(std::move(weights)) {
    if (!limits.max_pending || !limits.max_per_tenant || !limits.quantum) {
        throw std::invalid_argument("Queue caps and quantum must be positive");
    }
    for (const auto& entry : weights_) {
        if (!entry.second) {
            throw std::invalid_argument("Tenant weights must be positive");
        }
    }
}

bool DrrFairQueue::enqueue(Request request, Nanoseconds now_ns) {
    const std::lock_guard lock(mutex_);
    if (stats_.pending == limits_.max_pending) {
        ++stats_.rejected;
        return false;
    }
    auto [it, inserted] = tenants_.try_emplace(request.tenant_id);
    auto& tenant = it->second;
    if (tenant.fifo.size() == limits_.max_per_tenant) {
        ++stats_.rejected;
        return false;
    }
    if (inserted) {
        const auto weight = weights_.find(request.tenant_id);
        tenant.quantum = static_cast<std::uint64_t>(limits_.quantum) *
                         (weight == weights_.end() ? 1U : weight->second);
        try {
            tenant.fifo.push_back({request, now_ns});
            active_.push_back(request.tenant_id);
        } catch (...) {
            tenants_.erase(it);
            throw;
        }
    } else {
        tenant.fifo.push_back({request, now_ns});
    }
    ++stats_.pending;
    return true;
}

std::optional<Dispatch> DrrFairQueue::try_dequeue(Nanoseconds now_ns) {
    const std::lock_guard lock(mutex_);
    if (active_.empty()) {
        return std::nullopt;
    }

    std::size_t misses = 0;
    std::uint64_t skip = (std::numeric_limits<std::uint64_t>::max)();
    const auto rotate = [this] {
        active_.splice(active_.end(), active_, active_.begin());
        continuing_visit_ = false;
    };
    for (;;) {
        const auto it = tenants_.find(active_.front());
        auto& tenant = it->second;
        if (!continuing_visit_) {
            tenant.deficit += tenant.quantum;
        }
        const auto& head = tenant.fifo.front();
        const auto cost = charge(head.request);
        if (cost > tenant.deficit) {
            skip = std::min(skip, (cost - tenant.deficit - 1) / tenant.quantum);
            rotate();
            if (++misses == active_.size()) {
                // All heads were too expensive. Skip only whole rounds in
                // which no tenant could dispatch, preserving the visit order.
                if (skip) {
                    for (auto& entry : tenants_) {
                        entry.second.deficit += skip * entry.second.quantum;
                    }
                }
                misses = 0;
                skip = 0;
            }
            continue;
        }

        const auto wait = now_ns - std::min(head.arrival, now_ns);
        const Dispatch result{head.request, wait};
        tenant.deficit -= cost;
        tenant.fifo.pop_front();
        if (tenant.fifo.empty()) {
            // A returning tenant starts a fresh visit with no saved credit.
            active_.pop_front();
            tenants_.erase(it);
            continuing_visit_ = false;
        } else if (charge(tenant.fifo.front().request) > tenant.deficit) {
            rotate();
        } else {
            continuing_visit_ = true;
        }
        --stats_.pending;
        ++stats_.dispatched;
        stats_.max_wait_ns = std::max(stats_.max_wait_ns, wait);
        const auto space = (std::numeric_limits<Nanoseconds>::max)() - stats_.total_wait_ns;
        stats_.total_wait_ns += std::min(space, wait);
        return result;
    }
}

QueueStats DrrFairQueue::stats() const {
    const std::lock_guard lock(mutex_);
    auto result = stats_;
    result.active_tenants = active_.size();
    return result;
}
} // namespace rate_limiter
