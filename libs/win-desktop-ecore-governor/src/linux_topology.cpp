#include "linux_topology.hpp"

#include <algorithm>
#include <cerrno>
#include <fstream>
#include <map>
#include <string>
#include <system_error>
#include <utility>

namespace ecore {
namespace {

std::uint32_t read_number(const std::filesystem::path& path, std::uint32_t fallback = 0) {
    std::ifstream input(path);
    std::uint32_t value{};
    return input >> value ? value : fallback;
}

struct Sample {
    std::uint32_t capacity = 0;
    std::uint32_t frequency = 0;
    std::vector<std::size_t> cpus;
};

// A preferred core may boost slightly above other cores of the same type.
// Split frequency tiers at the largest gap of at least 10% of the upper rate.
void group_frequencies(std::vector<Core>& cores) {
    std::sort(cores.begin(), cores.end(), [](const Core& a, const Core& b) {
        return a.efficiency_class < b.efficiency_class;
    });
    std::uint32_t gap = 0;
    std::size_t split = 0;
    for (std::size_t i = 1; i < cores.size(); ++i) {
        const auto upper = cores[i].efficiency_class;
        const auto delta = upper - cores[i - 1].efficiency_class;
        if (delta > gap && 10ULL * delta >= upper) {
            gap = delta;
            split = i;
        }
    }
    const auto low = cores.front().efficiency_class;
    const auto high = cores.back().efficiency_class;
    for (std::size_t i = 0; i < cores.size(); ++i) {
        cores[i].efficiency_class = i < split ? low : high;
    }
}

} // namespace

Topology detail::read_sysfs(const std::filesystem::path& root, const CpuMask& allowed) {
    std::map<std::size_t, Sample> samples;
    for (std::size_t id = 0; id < allowed.size(); ++id) {
        if (!allowed[id]) {
            continue;
        }
        const auto dir = root / ("cpu" + std::to_string(id));
        // The first ID in the sorted sibling list identifies the whole core,
        // including when that first sibling is outside the calling thread's set.
        const auto leader = read_number(dir / "topology/thread_siblings_list",
                                        static_cast<std::uint32_t>(id));
        auto& sample = samples[leader];
        sample.cpus.push_back(id);
        sample.capacity = std::max(sample.capacity, read_number(dir / "cpu_capacity"));
        sample.frequency = std::max(sample.frequency, read_number(dir / "cpufreq/cpuinfo_max_freq"));
    }

    // Compare like units across all physical cores. Missing measurements must
    // never turn an unmeasured core into an efficiency core.
    const auto usable = [&samples](auto metric) {
        if (samples.empty()) {
            return false;
        }
        const auto first = samples.begin()->second.*metric;
        bool varies = false;
        for (const auto& entry : samples) {
            const auto value = entry.second.*metric;
            if (value == 0) {
                return false;
            }
            varies |= value != first;
        }
        return varies;
    };
    const auto metric = usable(&Sample::capacity) ? &Sample::capacity :
                        usable(&Sample::frequency) ? &Sample::frequency : nullptr;
    std::vector<Core> cores;
    cores.reserve(samples.size());
    for (auto& entry : samples) {
        auto& sample = entry.second;
        cores.push_back({metric ? sample.*metric : 0u, std::move(sample.cpus)});
    }
    if (metric == &Sample::frequency) {
        group_frequencies(cores);
    }
    return Topology(std::move(cores));
}

Topology Topology::detect() {
    detail::NativeMask native{};
    if (sched_getaffinity(0, sizeof(native), native) != 0) {
        throw std::system_error(errno, std::generic_category(), "sched_getaffinity");
    }
    CpuMask allowed;
    for (std::size_t id = 0; id < allowed.size(); ++id) {
        if (CPU_ISSET(id % CPU_SETSIZE, &native[id / CPU_SETSIZE])) {
            allowed.set(id);
        }
    }
    return detail::read_sysfs("/sys/devices/system/cpu", allowed);
}

} // namespace ecore
