#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0601
#endif
#include <windows.h>
#elif defined(__linux__)
#include <sched.h>
#endif

#include "llc_scratch/topology.hpp"

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstring>
#include <fstream>
#include <string>
#include <thread>

namespace llc_scratch {
namespace {

#if defined(__linux__)
// CPU lists start with the lowest logical CPU in the group. That number
// distinguishes identically numbered cores on different sockets.
std::uint32_t first_cpu(const std::string& path, std::uint32_t fallback) {
    std::uint32_t first{};
    return (std::ifstream(path) >> first) ? first : fallback;
}

std::uint32_t l3_domain(const std::string& root) {
    for (unsigned i = 0; ; ++i) {
        const auto index = root + "/cache/index" + std::to_string(i);
        unsigned level{};
        if (!(std::ifstream(index + "/level") >> level)) {
            return 0;
        }
        if (level == 3) {
            return first_cpu(index + "/shared_cpu_list", 0);
        }
    }
}
#endif

} // namespace

std::vector<CoreLocation> detect_cores() {
    std::vector<CoreLocation> result;
#if defined(__linux__)
    cpu_set_t allowed{};
    if (sched_getaffinity(0, sizeof(allowed), &allowed) == 0) {
        for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
            if (CPU_ISSET(cpu, &allowed)) {
                const auto root = "/sys/devices/system/cpu/cpu" + std::to_string(cpu);
                const auto core = first_cpu(root + "/topology/thread_siblings_list",
                                            static_cast<std::uint32_t>(cpu));
                result.push_back({l3_domain(root), core});
            }
        }
    }
#elif defined(_WIN32)
    DWORD bytes{};
    GetLogicalProcessorInformationEx(RelationAll, nullptr, &bytes);
    std::vector<std::byte> records(bytes);
    if (bytes && GetLogicalProcessorInformationEx(RelationAll,
            reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(records.data()), &bytes)) {
        std::vector<GROUP_AFFINITY> cores;
        std::vector<GROUP_AFFINITY> caches;
        std::size_t offset = 0;
        // Records are variable length. Copy only the fixed fields we use.
        using Record = SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX;
        constexpr auto header = offsetof(Record, Processor);
        while (bytes - offset >= header) {
            Record record{};
            std::memcpy(&record, records.data() + offset, header);
            if (record.Size < header || record.Size > bytes - offset) {
                break;
            }
            std::memcpy(&record, records.data() + offset,
                        (std::min)(sizeof(record), static_cast<std::size_t>(record.Size)));
            offset += record.Size;
            if (record.Relationship == RelationProcessorCore && record.Processor.GroupCount) {
                cores.push_back(record.Processor.GroupMask[0]);
            } else if (record.Relationship == RelationCache && record.Cache.Level == 3) {
                caches.push_back(record.Cache.GroupMask);
            }
        }
        const auto label = [](const GROUP_AFFINITY& set) {
            return (static_cast<std::uint32_t>(set.Group) << 16) |
                   static_cast<std::uint32_t>(std::countr_zero(set.Mask));
        };
        for (const auto& core : cores) {
            std::uint32_t domain = 0;
            for (const auto& cache : caches) {
                if (core.Group == cache.Group && (core.Mask & cache.Mask)) {
                    domain = label(cache);
                    break;
                }
            }
            result.push_back({domain, label(core)});
        }
    }
#endif
    if (result.empty()) {
        const auto count = (std::max)(1u, std::thread::hardware_concurrency());
        for (unsigned i = 0; i < count; ++i) {
            result.push_back({0, i});
        }
    }
    std::sort(result.begin(), result.end());
    result.erase(std::unique(result.begin(), result.end()), result.end());
    return result;
}

} // namespace llc_scratch
