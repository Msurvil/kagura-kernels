// SPDX-License-Identifier: MIT
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <pthread.h>
#include <sched.h>

#include <cerrno>
#include <fstream>
#include <set>
#include <string>
#endif

#include "platform.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <system_error>
#include <tuple>
#include <utility>

namespace hybrid::detail {
namespace {

// On systems with more than two capacity levels, separate the two tiers at
// the largest gap. Never compare a missing value to a real measurement.
std::uint64_t cutoff(std::span<const Candidate> candidates,
                     std::uint64_t Candidate::*metric) {
    std::vector<std::uint64_t> values;
    for (const auto& candidate : candidates) {
        const auto value = candidate.*metric;
        if (!value) return 0;
        values.push_back(value);
    }
    std::sort(values.begin(), values.end());
    std::uint64_t gap = 0;
    std::uint64_t threshold = 0;
    for (std::size_t i = 1; i < values.size(); ++i) {
        if (values[i] - values[i - 1] > gap) {
            gap = values[i] - values[i - 1];
            threshold = values[i];
        }
    }
    return threshold;
}

#ifdef _WIN32

template<class Relationship>
unsigned efficiency_class(const Relationship& processor) {
    if constexpr (requires { processor.EfficiencyClass; }) {
        return processor.EfficiencyClass;
    } else {
        // Older MinGW headers name the byte after Flags as part of Reserved.
        static_assert(offsetof(Relationship, Reserved) == 1);
        return processor.Reserved[0];
    }
}

std::vector<Candidate> enumerate() {
    DWORD bytes = 0;
    std::vector<unsigned char> buffer;
    while (!GetLogicalProcessorInformationEx(RelationProcessorCore,
            reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buffer.data()), &bytes)) {
        const DWORD error = GetLastError();
        if (error != ERROR_INSUFFICIENT_BUFFER || bytes <= buffer.size()) {
            throw std::system_error(static_cast<int>(error), std::system_category(),
                                    "GetLogicalProcessorInformationEx");
        }
        buffer.resize(bytes);
    }

    DWORD_PTR allowed = ~DWORD_PTR{0};
    if (GetActiveProcessorGroupCount() == 1) {
        DWORD_PTR system_mask = 0;
        if (!GetProcessAffinityMask(GetCurrentProcess(), &allowed, &system_mask)) {
            throw std::system_error(static_cast<int>(GetLastError()), std::system_category(),
                                    "GetProcessAffinityMask");
        }
    }
    std::vector<Candidate> cores;
    for (DWORD offset = 0; offset < bytes;) {
        const auto* entry = reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(
            buffer.data() + offset);
        const auto& processor = entry->Processor;
        for (WORD g = 0; g < processor.GroupCount; ++g) {
            const auto& affinity = processor.GroupMask[g];
            const auto mask = affinity.Mask & allowed;
            if (!mask) continue;
            // EfficiencyClass zero is valid, so shift the whole scale by one.
            cores.push_back({affinity.Group, static_cast<std::uint32_t>(std::countr_zero(mask)),
                             1u + efficiency_class(processor), 0});
            break; // Skip all other SMT siblings of this physical core.
        }
        offset += entry->Size;
    }
    return cores;
}

#else

std::uint64_t metric(const std::string& path) {
    std::ifstream file(path);
    std::uint64_t value = 0;
    if (!(file >> value)) return 0;
    return value;
}

std::string physical_key(const std::string& base) {
    std::string siblings;
    if (std::ifstream(base + "thread_siblings_list") >> siblings) return siblings;
    int package = -1;
    int core = -1;
    if ((std::ifstream(base + "physical_package_id") >> package) &&
        (std::ifstream(base + "core_id") >> core) && package >= 0 && core >= 0) {
        return "package" + std::to_string(package) + "/core" + std::to_string(core);
    }
    return base; // No SMT metadata available in some VMs.
}

std::vector<Candidate> enumerate() {
    // Grow past CPU_SETSIZE on large hosts. A restricted cpuset may be sparse.
    std::vector<cpu_set_t> mask(1);
    while (sched_getaffinity(0, mask.size() * sizeof(cpu_set_t), mask.data()) != 0) {
        if (errno != EINVAL) throw std::system_error(errno, std::generic_category(),
                                                    "sched_getaffinity");
        mask.resize(mask.size() * 2);
    }
    const std::size_t bytes = mask.size() * sizeof(cpu_set_t);
    std::set<std::string> seen;
    std::vector<Candidate> cores;
    for (std::size_t cpu = 0; cpu < bytes * 8; ++cpu) {
        if (!CPU_ISSET_S(cpu, bytes, mask.data())) continue;
        const auto base = "/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/";
        if (!seen.insert(physical_key(base + "topology/")).second) continue;
        cores.push_back({0, static_cast<std::uint32_t>(cpu), metric(base + "cpu_capacity"),
                         metric(base + "cpufreq/cpuinfo_max_freq")});
    }
    return cores;
}

#endif
} // namespace

std::vector<Core> classify(std::span<const Candidate> candidates) {
    auto metric_field = &Candidate::capacity;
    auto threshold = cutoff(candidates, metric_field);
    if (!threshold) {
        metric_field = &Candidate::frequency;
        threshold = cutoff(candidates, metric_field);
    }
    std::vector<Core> cores;
    for (const auto& candidate : candidates) {
        auto kind = CoreKind::uniform;
        if (threshold) {
            kind = candidate.*metric_field >= threshold ? CoreKind::performance
                                                        : CoreKind::efficiency;
        }
        cores.push_back({candidate.group, candidate.cpu, kind, 0.0});
    }
    std::sort(cores.begin(), cores.end(), [](const Core& a, const Core& b) {
        return std::tie(a.group, a.cpu) < std::tie(b.group, b.cpu);
    });
    return cores;
}

int pin_current(const Core& core) noexcept {
#ifdef _WIN32
    GROUP_AFFINITY target{};
    target.Group = core.group;
    target.Mask = KAFFINITY{1} << core.cpu;
    if (GetActiveProcessorGroupCount() == 1) {
        if (SetThreadAffinityMask(GetCurrentThread(), target.Mask)) return 0;
    } else if (SetThreadGroupAffinity(GetCurrentThread(), &target, nullptr)) {
        return 0;
    }
    return static_cast<int>(GetLastError());
#else
    const auto count = static_cast<std::size_t>(core.cpu) + 1;
    const auto bytes = CPU_ALLOC_SIZE(count);
    cpu_set_t* mask = CPU_ALLOC(count);
    if (!mask) return ENOMEM;
    CPU_ZERO_S(bytes, mask);
    CPU_SET_S(core.cpu, bytes, mask);
    const int result = pthread_setaffinity_np(pthread_self(), bytes, mask);
    CPU_FREE(mask);
    return result;
#endif
}

} // namespace hybrid::detail

namespace hybrid {

TopologyConfig TopologyConfig::detect(std::size_t reserve_e_cores) {
    return {detail::classify(detail::enumerate()), reserve_e_cores, false};
}

TopologyConfig TopologyConfig::synthetic(std::size_t p_cores, std::size_t e_cores,
                                         std::size_t reserve_e_cores,
                                         double p_rate, double e_rate) {
    constexpr auto limit = std::numeric_limits<std::uint32_t>::max();
    if (p_cores > limit || e_cores > limit - p_cores ||
        !std::isfinite(p_rate) || p_rate <= 0 || !std::isfinite(e_rate) || e_rate <= 0) {
        throw std::invalid_argument("invalid synthetic topology");
    }
    std::vector<Core> cores;
    for (std::size_t i = 0; i < p_cores + e_cores; ++i) {
        const bool fast = i < p_cores;
        cores.push_back({0, static_cast<std::uint32_t>(i),
                         fast ? CoreKind::performance : CoreKind::efficiency,
                         fast ? p_rate : e_rate});
    }
    return {std::move(cores), reserve_e_cores, true};
}

TopologyConfig::TopologyConfig(std::vector<Core> cores, std::size_t reserve, bool synthetic)
    : synthetic_(synthetic) {
    if (reserve >= cores.size()) throw std::invalid_argument("no usable cores");
    // Walking backwards also handles interleaved P/E IDs. A uniform live
    // topology reserves its trailing physical cores when no tiers are visible.
    for (auto it = cores.rbegin(); it != cores.rend(); ++it) {
        if (reserved_.size() < reserve && it->kind != CoreKind::performance) {
            reserved_.push_back(*it);
        } else {
            workers_.push_back(*it);
        }
    }
    if (reserved_.size() != reserve) throw std::invalid_argument("too few E-cores to reserve");
    std::reverse(workers_.begin(), workers_.end());
    std::reverse(reserved_.begin(), reserved_.end());
}

} // namespace hybrid
