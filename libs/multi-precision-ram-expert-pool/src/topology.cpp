// SPDX-License-Identifier: MIT
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#elif defined(__linux__)
#include <sched.h>
#endif
#include "kernels.hpp"
#include <algorithm>
#include <fstream>
#include <set>
#include <string>
#include <thread>

namespace mpram {

std::vector<Core> select_cores(std::span<const Core> cores, std::size_t reserve, std::size_t limit) {
    std::vector<Core> selected;
    for (auto c : cores)
        if (!c.efficiency) selected.push_back(c);
    auto count = selected.size();
    for (auto c : cores)
        if (c.efficiency) selected.push_back(c);
    selected.resize(selected.size() - std::min(reserve, selected.size() - count));
    if (limit && limit < selected.size()) selected.resize(limit);
    return selected;
}

#ifdef __linux__
namespace {
std::set<unsigned> atom_cpus() {
    std::ifstream file("/sys/bus/event_source/devices/cpu_atom/cpus");
    std::set<unsigned> cpus;
    unsigned first;
    while (file >> first) {
        unsigned last = first;
        if (file.peek() == '-') {
            file.get();
            if (!(file >> last)) break;
        }
        for (unsigned i = first; i <= last && i < CPU_SETSIZE; ++i) cpus.insert(i);
        if (file.get() != ',') break;
    }
    return cpus;
}

int read_number(const std::string& path) {
    int n;
    return (std::ifstream(path) >> n) ? n : -1;
}
} // namespace
#endif

std::vector<Core> discover_cores() {
    std::vector<Core> result;
#ifdef _WIN32
    DWORD bytes = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &bytes);
    std::vector<unsigned char> buffer(bytes);
    auto* info = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buffer.data());
    if (bytes && GetLogicalProcessorInformationEx(RelationProcessorCore, info, &bytes)) {
        DWORD_PTR allowed = ~DWORD_PTR{}, system_mask{};
        if (GetActiveProcessorGroupCount() == 1)
            GetProcessAffinityMask(GetCurrentProcess(), &allowed, &system_mask);
        std::vector<unsigned> classes;
        for (DWORD off = 0; off < bytes; off += info->Size) {
            info = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buffer.data() + off);
            const auto& core = info->Processor;
            for (WORD i = 0; i < core.GroupCount; ++i) {
                const auto group = core.GroupMask[i];
                const auto mask = group.Mask & allowed;
                if (!mask) continue;
                result.push_back({group.Group, unsigned(std::countr_zero(mask)), false});
#if defined(__MINGW32__)
                // Older MinGW headers still name the EfficiencyClass byte Reserved[0].
                classes.push_back(reinterpret_cast<const unsigned char*>(&core)[1]);
#else
                classes.push_back(core.EfficiencyClass);
#endif
                break;
            }
        }
        if (!classes.empty()) {
            const unsigned fastest = *std::max_element(classes.begin(), classes.end());
            for (std::size_t i = 0; i < classes.size(); ++i)
                result[i].efficiency = classes[i] < fastest;
        }
    }
#elif defined(__linux__)
    cpu_set_t allowed;
    if (sched_getaffinity(0, sizeof(allowed), &allowed) == 0) {
        const auto atoms = atom_cpus();
        std::set<std::string> siblings;
        std::vector<int> capacities;
        for (unsigned cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
            if (!CPU_ISSET(cpu, &allowed)) continue;
            const auto path = "/sys/devices/system/cpu/cpu" + std::to_string(cpu) + "/";
            std::string group;
            if (std::ifstream(path + "topology/thread_siblings_list") >> group)
                if (!siblings.insert(group).second) continue;
            const int type = read_number(path + "topology/core_type");
            result.push_back({0, cpu, atoms.contains(cpu) || type == 1 || type == 0x20});
            capacities.push_back(read_number(path + "cpu_capacity"));
        }
        if (!capacities.empty()) {
            const int fastest = *std::max_element(capacities.begin(), capacities.end());
            for (std::size_t i = 0; i < capacities.size(); ++i)
                if (capacities[i] > 0 && capacities[i] < fastest) result[i].efficiency = true;
        }
    }
#endif
    if (result.empty()) {
        const auto n = std::max(1u, std::thread::hardware_concurrency());
        for (unsigned i = 0; i < n; ++i) result.push_back({0, i, false});
    }
    return result;
}

bool detail::pin_thread(Core c) noexcept {
#ifdef _WIN32
    if (c.cpu >= sizeof(KAFFINITY) * 8) return false;
    GROUP_AFFINITY mask{};
    mask.Group = static_cast<WORD>(c.group);
    mask.Mask = KAFFINITY{1} << c.cpu;
    return SetThreadGroupAffinity(GetCurrentThread(), &mask, nullptr) != 0;
#elif defined(__linux__)
    if (c.cpu >= CPU_SETSIZE) return false;
    cpu_set_t mask;
    CPU_ZERO(&mask);
    CPU_SET(c.cpu, &mask);
    return sched_setaffinity(0, sizeof(mask), &mask) == 0;
#else
    (void)c;
    return false;
#endif
}
} // namespace mpram
