// SPDX-License-Identifier: MIT
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

#include "native.hpp"

#include <cstring>
#include <utility>

namespace adl::detail {
namespace {

std::error_code win_error(DWORD code) noexcept {
    return {static_cast<int>(code), std::system_category()};
}

using mask_words = std::array<std::uintptr_t, sizeof(cpu_mask) / sizeof(std::uintptr_t)>;
static_assert(sizeof(KAFFINITY) == sizeof(std::uintptr_t));

constexpr cpu_mask from_native(KAFFINITY bits) noexcept {
    return std::bit_cast<cpu_mask>(mask_words{bits});
}

constexpr KAFFINITY to_native(const cpu_mask& mask) noexcept {
    return std::bit_cast<mask_words>(mask)[0];
}

template<class Processor>
unsigned efficiency_class(const Processor& processor) {
    if constexpr (requires { processor.EfficiencyClass; }) {
        return processor.EfficiencyClass;
    } else {
        // Older MinGW headers name the EfficiencyClass byte Reserved[0].
        static_assert(offsetof(Processor, Reserved) == 1);
        return processor.Reserved[0];
    }
}

std::vector<std::byte> core_records() {
    DWORD size = 0;
    std::vector<std::byte> buffer;
    for (;;) {
        auto* data = buffer.empty() ? nullptr :
            reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buffer.data());
        if (GetLogicalProcessorInformationEx(RelationProcessorCore, data, &size)) {
            buffer.resize(size);
            return buffer;
        }
        const auto code = GetLastError();
        if (code != ERROR_INSUFFICIENT_BUFFER || size <= buffer.size())
            throw std::system_error(win_error(code), "GetLogicalProcessorInformationEx");
        buffer.resize(size);
    }
}

[[noreturn]] void invalid_record() {
    throw std::system_error(win_error(ERROR_INVALID_DATA), "processor core record");
}

} // namespace

std::error_code read_affinity(cpu_mask& result) noexcept {
    // A default Windows 11 thread may span multiple groups. Reading only
    // its primary group cannot capture enough state for an exact restore.
    if (GetActiveProcessorGroupCount() != 1)
        return std::make_error_code(std::errc::operation_not_supported);
    GROUP_AFFINITY group{};
    if (!GetThreadGroupAffinity(GetCurrentThread(), &group)) return win_error(GetLastError());
    result = from_native(group.Mask);
    return {};
}

std::error_code write_affinity(const cpu_mask& mask) noexcept {
    GROUP_AFFINITY group{};
    group.Mask = to_native(mask);
    if (!SetThreadGroupAffinity(GetCurrentThread(), &group, nullptr))
        return win_error(GetLastError());
    return {};
}

topology read_cores(const cpu_mask& allowed) {
    const auto records = core_records();
    using record = SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX;
    constexpr auto header_size = offsetof(record, Processor);
    std::vector<core> cores;
    std::size_t pos = 0;
    while (pos < records.size()) {
        // The records have variable lengths. Copy only the required fields
        // rather than assuming the size of the largest union member.
        if (records.size() - pos < header_size) invalid_record();
        const auto* data = records.data() + pos;
        DWORD size{};
        std::memcpy(&size, data + offsetof(record, Size), sizeof(size));
        if (size > records.size() - pos || size < header_size + sizeof(PROCESSOR_RELATIONSHIP))
            invalid_record();
        PROCESSOR_RELATIONSHIP processor{};
        std::memcpy(&processor, data + header_size, sizeof(processor));
        if (processor.GroupCount != 1 || processor.GroupMask[0].Group != 0) invalid_record();

        const auto visible = from_native(processor.GroupMask[0].Mask) & allowed;
        core entry{{}, efficiency_class(processor)};
        for (unsigned cpu = 0; cpu < std::numeric_limits<KAFFINITY>::digits; ++cpu) {
            if (visible.contains(cpu)) entry.cpus.push_back(cpu);
        }
        if (!entry.cpus.empty()) cores.push_back(std::move(entry));
        pos += size;
    }
    if (cores.empty()) invalid_record();
    topology result(std::move(cores));
    if (result.available() != allowed) invalid_record();
    return result;
}

} // namespace adl::detail

namespace adl {

topology detect_topology() {
    return detail::read_cores(current_affinity());
}

} // namespace adl
