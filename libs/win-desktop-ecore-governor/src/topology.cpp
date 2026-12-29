#include <ecore/topology.hpp>

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace ecore {

Topology::Topology(std::vector<Core> cores) : cores_(std::move(cores)) {
    if (cores_.empty()) {
        throw std::invalid_argument("topology has no cores");
    }

    CpuMask seen;
    std::uint32_t fastest = 0;
    for (auto& core : cores_) {
        if (core.logical_cpus.empty()) {
            throw std::invalid_argument("core has no logical CPUs");
        }
        for (const auto id : core.logical_cpus) {
            if (id >= max_logical_cpus || seen[id]) {
                throw std::invalid_argument("logical CPU ID is out of range or duplicated");
            }
            seen.set(id);
        }
        std::sort(core.logical_cpus.begin(), core.logical_cpus.end());
        fastest = std::max(fastest, core.efficiency_class);
    }
    logical_count_ = seen.count();

    std::sort(cores_.begin(), cores_.end(), [fastest](const Core& a, const Core& b) {
        const bool ap = a.efficiency_class == fastest;
        const bool bp = b.efficiency_class == fastest;
        return ap != bp ? ap : a.logical_cpus.front() < b.logical_cpus.front();
    });
    while (performance_count_ < cores_.size() &&
           cores_[performance_count_].efficiency_class == fastest) {
        ++performance_count_;
    }
}

Topology Topology::synthetic(std::size_t performance, std::size_t efficiency,
                             std::size_t threads_per_p, std::size_t threads_per_e) {
    if (threads_per_p == 0 || threads_per_e == 0 ||
        performance > max_logical_cpus / threads_per_p ||
        efficiency > (max_logical_cpus - performance * threads_per_p) / threads_per_e) {
        throw std::invalid_argument("invalid synthetic topology dimensions");
    }
    std::vector<Core> cores;
    cores.reserve(performance + efficiency);
    std::size_t id = 0;
    for (std::size_t i = 0; i < performance + efficiency; ++i) {
        const bool fast = i < performance;
        const auto width = fast ? threads_per_p : threads_per_e;
        Core core{fast ? 1u : 0u, {}};
        core.logical_cpus.reserve(width);
        for (std::size_t j = 0; j < width; ++j) {
            core.logical_cpus.push_back(id++);
        }
        cores.push_back(std::move(core));
    }
    return Topology(std::move(cores));
}

std::span<const Core> Topology::performance_cores() const noexcept {
    return std::span{cores_}.first(performance_count_);
}

std::span<const Core> Topology::efficiency_cores() const noexcept {
    return std::span{cores_}.subspan(performance_count_);
}

} // namespace ecore
