#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <psapi.h>
#else
#include <cerrno>
#include <charconv>
#include <cstring>
#include <fcntl.h>
#include <limits>
#include <sys/syscall.h>
#include <unistd.h>
#endif

#include "leak_guard/sampler.hpp"

namespace leak_guard {
namespace {

#ifdef _WIN32

bool read_process(ResourceSample& out) noexcept {
    const HANDLE process = GetCurrentProcess();
    PROCESS_MEMORY_COUNTERS memory{};
    memory.cb = static_cast<DWORD>(sizeof(memory));
    DWORD handles{};
    if (!GetProcessMemoryInfo(process, &memory, memory.cb) ||
        !GetProcessHandleCount(process, &handles)) {
        return false;
    }
    out.rss_bytes = memory.WorkingSetSize;
    out.fd_count = handles;

    // Count all mapped, reserved and committed space, including shared regions.
    // Private commit alone misses address-space reservations.
    SYSTEM_INFO info{};
    GetSystemInfo(&info);
    const auto last = reinterpret_cast<std::uintptr_t>(info.lpMaximumApplicationAddress);
    std::uintptr_t address = 0;
    for (;;) {
        MEMORY_BASIC_INFORMATION region{};
        if (VirtualQuery(reinterpret_cast<const void*>(address), &region, sizeof(region)) == 0 ||
            region.RegionSize == 0) {
            return false;
        }
        if (region.State != MEM_FREE) {
            out.virtual_bytes += region.RegionSize;
        }
        if (region.RegionSize > last - address) {
            return true;
        }
        address += region.RegionSize;
    }
}

#else

class ProcFile {
public:
    explicit ProcFile(const char* path, int flags = 0) noexcept {
        do {
            fd_ = ::open(path, O_RDONLY | O_CLOEXEC | flags);
        } while (fd_ == -1 && errno == EINTR);
    }
    ~ProcFile() {
        if (fd_ >= 0) {
            ::close(fd_);
        }
    }
    ProcFile(const ProcFile&) = delete;
    ProcFile& operator=(const ProcFile&) = delete;
    int get() const noexcept { return fd_; }

private:
    int fd_;
};

bool read_memory(ResourceSample& out) noexcept {
    const ProcFile statm("/proc/self/statm");
    const long page_size = ::sysconf(_SC_PAGESIZE);
    if (statm.get() < 0 || page_size <= 0) {
        return false;
    }
    char buffer[256];
    std::size_t used = 0;
    while (used < sizeof(buffer)) {
        const auto n = ::read(statm.get(), buffer + used, sizeof(buffer) - used);
        if (n < 0 && errno == EINTR) {
            continue;
        }
        if (n < 0) {
            return false;
        }
        if (n == 0) {
            break;
        }
        used += static_cast<std::size_t>(n);
        if (buffer[used - 1] == '\n') {
            break;
        }
    }
    const char* next = buffer;
    const char* const end = buffer + used;
    const auto scale = static_cast<std::uint64_t>(page_size);
    auto read_bytes = [&](std::uint64_t& bytes) {
        while (next != end && (*next == ' ' || *next == '\t')) {
            ++next;
        }
        std::uint64_t pages{};
        const auto [ptr, ec] = std::from_chars(next, end, pages);
        if (ec != std::errc{} || ptr == end ||
            (*ptr != ' ' && *ptr != '\t' && *ptr != '\n') ||
            pages > std::numeric_limits<std::uint64_t>::max() / scale) {
            return false;
        }
        next = ptr;
        bytes = pages * scale;
        return true;
    };
    return read_bytes(out.virtual_bytes) && read_bytes(out.rss_bytes);
}

bool read_fds(ResourceSample& out) noexcept {
    const ProcFile directory("/proc/self/fd", O_DIRECTORY);
    if (directory.get() < 0) {
        return false;
    }
    // getdents64 records start with two 64-bit fields, a 16-bit record
    // length and one type byte. Use a caller-owned buffer for every batch.
    constexpr std::size_t length_offset = 16;
    constexpr std::size_t name_offset = 19;
    alignas(std::uint64_t) char buffer[4096];
    std::uint64_t count = 0;
    for (;;) {
        const auto n = ::syscall(SYS_getdents64, directory.get(), buffer, sizeof(buffer));
        if (n < 0 && errno == EINTR) {
            continue;
        }
        if (n < 0) {
            return false;
        }
        if (n == 0) {
            break;
        }
        const auto size = static_cast<std::size_t>(n);
        for (std::size_t pos = 0; pos < size;) {
            if (size - pos <= name_offset) {
                return false;
            }
            std::uint16_t length{};
            std::memcpy(&length, buffer + pos + length_offset, sizeof(length));
            if (length <= name_offset || length > size - pos) {
                return false;
            }
            const char first = buffer[pos + name_offset];
            if (first >= '0' && first <= '9') {
                ++count;
            }
            pos += length;
        }
    }
    if (count == 0) {
        return false;
    }
    out.fd_count = count - 1; // Exclude the open directory itself.
    return true;
}

bool read_process(ResourceSample& out) noexcept {
    // Close statm before enumerating descriptors.
    return read_memory(out) && read_fds(out);
}

#endif

} // namespace

std::optional<ResourceSample> ResourceSampler::sample() {
    ResourceSample out{};
    if (!read_process(out)) {
        return std::nullopt;
    }
    if (vram_.read) {
        out.vram_bytes = vram_.read(vram_.context);
        if (!out.vram_bytes) {
            return std::nullopt;
        }
    }
    if (close_wait_.read) {
        out.close_wait_count = close_wait_.read(close_wait_.context);
        if (!out.close_wait_count) {
            return std::nullopt;
        }
    }
    return out;
}

} // namespace leak_guard
