// SPDX-License-Identifier: MIT
#include <adl/affinity.hpp>

#include <algorithm>
#include <utility>

namespace adl {

topology::topology(std::vector<core> cores) : cores_(std::move(cores)) {
    if (cores_.empty()) throw std::invalid_argument("empty topology");

    bool complete = true;
    for (auto& entry : cores_) {
        if (entry.cpus.empty()) throw std::invalid_argument("core without CPUs");
        std::sort(entry.cpus.begin(), entry.cpus.end());
        for (unsigned cpu : entry.cpus) {
            if (available_.contains(cpu)) throw std::invalid_argument("duplicate logical CPU");
            available_.set(cpu);
        }
        if (!entry.capacity) {
            complete = false;
            continue;
        }
        if (!low_ || *entry.capacity < *low_) low_ = entry.capacity;
        if (!high_ || *entry.capacity > *high_) high_ = entry.capacity;
    }
    std::sort(cores_.begin(), cores_.end(), [](const core& a, const core& b) {
        return a.cpus.front() < b.cpus.front();
    });

    // A uniform score does not distinguish P from E. Partial data can
    // also hide a whole tier, so do not infer any classes in that case.
    if (!complete || low_ == high_) {
        low_.reset();
        high_.reset();
        return;
    }
    for (std::size_t i = 0; i < cores_.size(); ++i) {
        if (kind(i) == core_kind::efficiency) efficiency_.push_back(i);
    }
}

core_kind topology::kind(std::size_t index) const {
    const auto capacity = cores_.at(index).capacity;
    if (low_ && capacity == low_) return core_kind::efficiency;
    if (high_ && capacity == high_) return core_kind::performance;
    return core_kind::unknown;
}

affinity_plan topology::plan(std::size_t reserve_e_cores) const noexcept {
    affinity_plan result{available_, {}, std::min(reserve_e_cores, efficiency_.size())};
    for (std::size_t n = 0; n < result.reserved_cores; ++n) {
        const auto index = efficiency_[efficiency_.size() - 1 - n];
        for (unsigned cpu : cores_[index].cpus) {
            result.reserved.set(cpu);
            result.workers.set(cpu, false);
        }
    }
    return result;
}

} // namespace adl
