#include <ecore/topology.hpp>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include <bit>
#include <cstring>
#include <stdexcept>
#include <system_error>
#include <utility>

namespace ecore {
namespace {

template<class Processor>
std::uint32_t efficiency_class(const Processor& processor) noexcept {
    if constexpr (requires { processor.EfficiencyClass; }) {
        return processor.EfficiencyClass;
    } else {
        // Older SDK declarations include this byte in the padding after Flags.
        return reinterpret_cast<const unsigned char*>(&processor)[1];
    }
}

} // namespace

Topology Topology::detect() {
    using Record = SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX;
    std::vector<std::byte> buffer;
    DWORD size = 0;
    // Retry if the required size changes between the query and the read.
    while (!GetLogicalProcessorInformationEx(RelationProcessorCore,
            buffer.empty() ? nullptr : reinterpret_cast<Record*>(buffer.data()), &size)) {
        const auto error = GetLastError();
        if (error != ERROR_INSUFFICIENT_BUFFER || size <= buffer.size()) {
            throw std::system_error(static_cast<int>(error), std::system_category(),
                                    "GetLogicalProcessorInformationEx");
        }
        buffer.resize(size);
    }

    std::vector<Core> cores;
    constexpr auto header = offsetof(Record, Processor) +
                            offsetof(PROCESSOR_RELATIONSHIP, GroupMask);
    for (std::size_t pos = 0; pos < size;) {
        if (size - pos < header + sizeof(GROUP_AFFINITY)) {
            throw std::runtime_error("truncated core information");
        }
        const auto& record = *reinterpret_cast<const Record*>(buffer.data() + pos);
        if (record.Relationship != RelationProcessorCore || record.Processor.GroupCount == 0 ||
            record.Size > size - pos ||
            record.Size < header + sizeof(GROUP_AFFINITY) * record.Processor.GroupCount) {
            throw std::runtime_error("invalid core information");
        }
        Core core{efficiency_class(record.Processor), {}};
        for (WORD i = 0; i < record.Processor.GroupCount; ++i) {
            GROUP_AFFINITY group{};
            std::memcpy(&group, buffer.data() + pos + header + i * sizeof(group), sizeof(group));
            for (auto mask = group.Mask; mask != 0; mask &= mask - 1) {
                const auto bit = static_cast<std::size_t>(std::countr_zero(mask));
                core.logical_cpus.push_back(group.Group * group_width + bit);
            }
        }
        cores.push_back(std::move(core));
        pos += record.Size;
    }
    return Topology(std::move(cores));
}

} // namespace ecore
#endif
