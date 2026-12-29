// SPDX-License-Identifier: MIT
#include "linux.hpp"
#include "native.hpp"

#include <sched.h>

#include <cerrno>
#include <charconv>
#include <fstream>
#include <string>
#include <string_view>
#include <utility>

namespace adl::detail {
namespace {

// Linux uses an array of native unsigned long words. Pass the entire buffer
// to libc, including on kernels configured for more than CPU_SETSIZE CPUs.
using native_mask = std::array<cpu_set_t, sizeof(cpu_mask) / sizeof(cpu_set_t)>;
static_assert(sizeof(native_mask) == sizeof(cpu_mask));
static_assert(sizeof(unsigned long) == sizeof(std::uintptr_t));

std::string read_token(const std::filesystem::path& file) {
    std::ifstream stream(file);
    std::string token;
    char extra;
    if (!(stream >> token) || (stream >> extra)) return {};
    return token;
}

std::optional<unsigned> take_number(std::string_view& text) {
    unsigned value{};
    const auto [end, ec] = std::from_chars(text.data(), text.data() + text.size(), value);
    if (ec != std::errc{}) return {};
    text.remove_prefix(static_cast<std::size_t>(end - text.data()));
    return value;
}

std::optional<unsigned> read_capacity(const std::filesystem::path& dir) {
    const auto token = read_token(dir / "cpu_capacity");
    std::string_view rest = token;
    const auto value = take_number(rest);
    if (!rest.empty() || value == 0) return {};
    return value;
}

// Parse the kernel's comma-separated list of numbers and inclusive ranges.
// Only the siblings visible to this thread belong in the snapshot.
std::vector<unsigned> read_siblings(const std::filesystem::path& dir, const cpu_mask& allowed) {
    auto token = read_token(dir / "topology" / "core_cpus_list");
    if (token.empty()) token = read_token(dir / "topology" / "thread_siblings_list");
    std::string_view list = token;
    std::vector<unsigned> result;
    unsigned next = 0;
    while (!list.empty()) {
        const auto first = take_number(list);
        if (!first || *first < next) return {};
        auto last = first;
        if (list.starts_with('-')) {
            list.remove_prefix(1);
            last = take_number(list);
        }
        if (!last || *last < *first || *last >= cpu_mask::limit) return {};
        for (auto cpu = *first; cpu <= *last; ++cpu) {
            if (allowed.contains(cpu)) result.push_back(cpu);
        }
        next = *last + 1;
        if (list.empty()) break;
        if (!list.starts_with(',') || list.size() == 1) return {};
        list.remove_prefix(1);
    }
    return result;
}

// Missing or contradictory sibling lists cannot support a physical-core
// reservation. Preserve all visible IDs without assigning any classes.
topology unclassified(const cpu_mask& allowed) {
    std::vector<core> cores;
    for (unsigned id = 0; id < cpu_mask::limit; ++id) {
        if (allowed.contains(id)) cores.push_back({{id}, std::nullopt});
    }
    return topology(std::move(cores));
}

} // namespace

std::error_code read_affinity(cpu_mask& result) noexcept {
    native_mask native{};
    if (sched_getaffinity(0, sizeof(native), native.data()) != 0)
        return {errno, std::generic_category()};
    result = std::bit_cast<cpu_mask>(native);
    return {};
}

std::error_code write_affinity(const cpu_mask& mask) noexcept {
    const auto native = std::bit_cast<native_mask>(mask);
    if (sched_setaffinity(0, sizeof(native), native.data()) != 0)
        return {errno, std::generic_category()};
    return {};
}

topology read_sysfs(const std::filesystem::path& cpu_root, const cpu_mask& allowed) {
    std::vector<core> cores;
    cpu_mask seen;
    for (unsigned cpu = 0; cpu < cpu_mask::limit; ++cpu) {
        if (!allowed.contains(cpu) || seen.contains(cpu)) continue;

        const auto dir = cpu_root / ("cpu" + std::to_string(cpu));
        core entry{read_siblings(dir, allowed), read_capacity(dir)};
        if (entry.cpus.empty() || entry.cpus.front() != cpu) return unclassified(allowed);
        for (unsigned id : entry.cpus) {
            if (seen.contains(id)) return unclassified(allowed);
            seen.set(id);
            if (id == cpu) continue;
            const auto sibling = cpu_root / ("cpu" + std::to_string(id));
            if (read_siblings(sibling, allowed) != entry.cpus) return unclassified(allowed);
            if (read_capacity(sibling) != entry.capacity) entry.capacity.reset();
        }
        cores.push_back(std::move(entry));
    }
    return topology(std::move(cores));
}

} // namespace adl::detail

namespace adl {

topology detect_topology() {
    return detail::read_sysfs("/sys/devices/system/cpu", current_affinity());
}

} // namespace adl
