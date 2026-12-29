#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <unistd.h>
#endif

#include "ram_detail.hpp"

#include <charconv>
#include <limits>

namespace pin_mon {
namespace {

std::string_view trim(std::string_view text) noexcept {
    constexpr auto spaces = " \t\r";
    const auto start = text.find_first_not_of(spaces);
    if (start == std::string_view::npos) {
        return {};
    }
    return text.substr(start, text.find_last_not_of(spaces) - start + 1);
}

bool parse_kib(std::string_view value, std::uint64_t& bytes) noexcept {
    value = trim(value);
    if (value.empty()) {
        return false;
    }
    std::uint64_t kib{};
    const char* end = value.data() + value.size();
    const auto result = std::from_chars(value.data(), end, kib);
    if (result.ec != std::errc{} || trim({result.ptr, end}) != "kB" ||
        kib > std::numeric_limits<std::uint64_t>::max() / 1024) {
        return false;
    }
    bytes = kib * 1024;
    return true;
}

} // namespace

std::optional<HostRamSample> detail::parse_meminfo(std::string_view text,
                                                  std::uint64_t tracked_pins) noexcept {
    HostRamSample sample{};
    sample.pinned_bytes = tracked_pins;
    struct Field {
        std::string_view key;
        std::uint64_t& value;
        bool required;
        bool seen = false;
    };
    Field fields[] = {
        {"MemTotal:", sample.total_phys, true},
        {"MemAvailable:", sample.avail_phys, true},
        {"CommitLimit:", sample.commit_limit, true},
        {"Committed_AS:", sample.commit_used, true},
        {"Mlocked:", sample.pinned_bytes, false},
    };
    while (!text.empty()) {
        const auto newline = text.find('\n');
        const auto line = text.substr(0, newline);
        for (auto& field : fields) {
            if (line.starts_with(field.key)) {
                if (field.seen || !parse_kib(line.substr(field.key.size()), field.value)) {
                    return std::nullopt;
                }
                field.seen = true;
                break;
            }
        }
        if (newline == std::string_view::npos) {
            break;
        }
        text.remove_prefix(newline + 1);
    }
    for (const auto& field : fields) {
        if (field.required && !field.seen) {
            return std::nullopt;
        }
    }
    if (sample.total_phys == 0 || sample.avail_phys > sample.total_phys) {
        return std::nullopt;
    }
    return sample;
}

std::optional<HostRamSample> detail::from_memory_status(std::uint64_t total_phys,
                                                       std::uint64_t avail_phys,
                                                       std::uint64_t total_page_file,
                                                       std::uint64_t avail_page_file,
                                                       std::uint64_t tracked_pins) noexcept {
    if (total_phys == 0 || avail_phys > total_phys || avail_page_file > total_page_file) {
        return std::nullopt;
    }
    return HostRamSample{total_phys, avail_phys, total_page_file,
                         total_page_file - avail_page_file, tracked_pins};
}

std::optional<HostRamSample> HostRamSampler::sample(std::uint64_t tracked_pins) const noexcept {
#ifdef _WIN32
    MEMORYSTATUSEX status{};
    status.dwLength = sizeof(status);
    if (!::GlobalMemoryStatusEx(&status)) {
        return std::nullopt;
    }
    return detail::from_memory_status(status.ullTotalPhys, status.ullAvailPhys,
                                      status.ullTotalPageFile, status.ullAvailPageFile,
                                      tracked_pins);
#else
    int fd;
    do {
        fd = ::open("/proc/meminfo", O_RDONLY | O_CLOEXEC);
    } while (fd == -1 && errno == EINTR);
    if (fd == -1) {
        return std::nullopt;
    }
    char buffer[16384];
    std::size_t used = 0;
    while (used < sizeof(buffer)) {
        const auto count = ::read(fd, buffer + used, sizeof(buffer) - used);
        if (count == 0) {
            break;
        }
        if (count < 0) {
            if (errno == EINTR) {
                continue;
            }
            ::close(fd);
            return std::nullopt;
        }
        used += static_cast<std::size_t>(count);
    }
    ::close(fd);
    if (used == sizeof(buffer)) {
        return std::nullopt;
    }
    return detail::parse_meminfo({buffer, used}, tracked_pins);
#endif
}

} // namespace pin_mon
