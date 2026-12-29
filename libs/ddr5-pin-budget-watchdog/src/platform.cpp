#include <ddr5/pin_budget.hpp>

#include <limits>
#include <utility>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#elif defined(__linux__)
#include "meminfo.hpp"

#include <cstdio>
#include <sys/mman.h>
#include <unistd.h>
#else
#error "ddr5-pin-budget-watchdog requires Windows or Linux"
#endif

namespace ddr5 {

void MockProbe::set(MemorySample value) noexcept {
    const std::lock_guard lock(mutex_);
    value_ = value;
}

MemorySample MockProbe::sample() noexcept {
    const std::lock_guard lock(mutex_);
    return value_;
}

MemorySample SystemProbe::sample() noexcept {
#if defined(_WIN32)
    MEMORYSTATUSEX status{};
    status.dwLength = sizeof(status);
    if (!::GlobalMemoryStatusEx(&status)) {
        return {};
    }
    return {status.ullTotalPhys, status.ullAvailPhys};
#else
    auto* file = std::fopen("/proc/meminfo", "r");
    if (!file) {
        return {};
    }
    char data[16384];
    const auto count = std::fread(data, 1, sizeof(data), file);
    const bool complete = std::feof(file) && !std::ferror(file);
    std::fclose(file);
    return complete ? detail::parse_meminfo({data, count}) : MemorySample{};
#endif
}

namespace {

std::size_t page_size() noexcept {
#if defined(_WIN32)
    SYSTEM_INFO info{};
    ::GetSystemInfo(&info);
    return info.dwPageSize;
#else
    const auto size = ::sysconf(_SC_PAGESIZE);
    return size > 0 ? static_cast<std::size_t>(size) : 0;
#endif
}

std::byte* map_pages(std::size_t size) noexcept {
#if defined(_WIN32)
    return static_cast<std::byte*>(
        ::VirtualAlloc(nullptr, size, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE));
#else
    auto* p = ::mmap(nullptr, size, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) {
        return nullptr;
    }
    if (!p) {
        ::munmap(p, size);
        return nullptr;
    }
    return static_cast<std::byte*>(p);
#endif
}

bool lock_pages(std::byte* data, std::size_t size) noexcept {
#if defined(_WIN32)
    return ::VirtualLock(data, size) != 0;
#else
    return ::mlock(data, size) == 0;
#endif
}

} // namespace

Buffer Watchdog::allocate(std::size_t bytes) noexcept {
    static const auto page = page_size();
    if (!page || !bytes || bytes > std::numeric_limits<std::size_t>::max() - (page - 1)) {
        return Buffer(nullptr, 0, Lease({}, 0, {Tier::denied, Reason::invalid_size}));
    }
    const auto rounded = ((bytes + page - 1) / page) * page;
    (void)refresh();
    auto lease = reserve(rounded, true);
    if (!lease) {
        return Buffer(nullptr, 0, std::move(lease));
    }
    auto* data = map_pages(rounded);
    if (!data) {
        return Buffer(nullptr, 0, Lease({}, 0, {Tier::denied, Reason::allocation_failed}));
    }
    if (lease.decision().tier == Tier::pinned && !lock_pages(data, rounded)) {
        lease.downgrade();
    }
    return Buffer(data, bytes, std::move(lease));
}

Buffer::Buffer(std::byte* data, std::size_t size, Lease lease) noexcept
    : lease_(std::move(lease)), data_(data), size_(size) {}

Buffer::~Buffer() { reset(); }

Buffer::Buffer(Buffer&& other) noexcept
    : lease_(std::move(other.lease_)), data_(std::exchange(other.data_, nullptr)),
      size_(std::exchange(other.size_, 0)) {}

Buffer& Buffer::operator=(Buffer&& other) noexcept {
    if (this != &other) {
        reset();
        lease_ = std::move(other.lease_);
        data_ = std::exchange(other.data_, nullptr);
        size_ = std::exchange(other.size_, 0);
    }
    return *this;
}

void Buffer::reset() noexcept {
    if (data_) {
        // Releasing the complete private mapping also removes its page locks.
#if defined(_WIN32)
        ::VirtualFree(data_, 0, MEM_RELEASE);
#else
        ::munmap(data_, static_cast<std::size_t>(lease_.bytes()));
#endif
        data_ = nullptr;
        size_ = 0;
    }
    lease_.reset();
}

} // namespace ddr5
