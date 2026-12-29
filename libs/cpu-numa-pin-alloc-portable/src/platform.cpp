#ifdef _WIN32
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
#else
#include <linux/mempolicy.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

#include "platform.hpp"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <limits>

namespace numa_alloc {

std::size_t PortableAlignedBuffer::system_page_size() noexcept {
    static const std::size_t size = []() -> std::size_t {
#ifdef _WIN32
        SYSTEM_INFO info{};
        ::GetSystemInfo(&info);
        return info.dwPageSize;
#else
        const long value = ::sysconf(_SC_PAGESIZE);
        return value > 0 ? static_cast<std::size_t>(value) : 4096;
#endif
    }();
    return size;
}

namespace detail {
namespace {

constexpr auto max_extent = static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max());

std::size_t round_up(std::size_t bytes, std::size_t unit) noexcept {
    if (bytes > max_extent - (unit - 1)) {
        return 0;
    }
    return (bytes + unit - 1) & ~(unit - 1);
}

#ifdef _WIN32
void* reserve(std::size_t extent, bool large, std::optional<std::uint32_t> node,
              bool& applied) noexcept {
    if (large && ::GetLargePageMinimum() != PortableAlignedBuffer::large_page_size) {
        return nullptr;
    }
    const DWORD flags = MEM_RESERVE | MEM_COMMIT | (large ? MEM_LARGE_PAGES : 0);
    ULONG highest = 0;
    if (node && ::GetNumaHighestNodeNumber(&highest) && *node <= highest) {
        if (void* base = ::VirtualAllocExNuma(::GetCurrentProcess(), nullptr, extent,
                                              flags, PAGE_READWRITE, *node)) {
            applied = true;
            return base;
        }
    }
    return ::VirtualAlloc(nullptr, extent, flags, PAGE_READWRITE);
}
#else
void* reserve(std::size_t extent, bool large) noexcept {
    int flags = MAP_PRIVATE | MAP_ANONYMOUS;
    if (large) {
#if defined(MAP_HUGETLB) && defined(MAP_HUGE_SHIFT)
        // Encode log2(2 MiB) explicitly, independent of the default huge page size.
        flags |= MAP_HUGETLB | (21 << MAP_HUGE_SHIFT);
#else
        return nullptr;
#endif
    }
    void* base = ::mmap(nullptr, extent, PROT_READ | PROT_WRITE, flags, -1, 0);
    if (base == nullptr) {
        // A mapping at address zero cannot serve as a C++ buffer.
        ::munmap(base, extent);
    }
    return base == MAP_FAILED ? nullptr : base;
}

bool prefer_node(void* address, std::size_t bytes, std::uint32_t node) noexcept {
#ifdef SYS_mbind
    // The kernel accepts at most a page of mask bits. Bound the stack use to 4 KiB.
    constexpr std::size_t word_bits = sizeof(unsigned long) * 8;
    constexpr std::size_t max_nodes = 4096 * 8;
    if (node >= max_nodes - 1) {
        return false;
    }
    std::array<unsigned long, max_nodes / word_bits> mask{};
    mask[node / word_bits] = 1UL << (node % word_bits);
    // Linux subtracts one from maxnode before counting mask bits. Omitting
    // this extra bit can turn the only preference into an empty (local) mask.
    return ::syscall(SYS_mbind, address, bytes, MPOL_PREFERRED,
                     mask.data(), node + 2UL, 0UL) == 0;
#else
    (void)address;
    (void)bytes;
    (void)node;
    return false;
#endif
}
#endif

} // namespace

Region map_pages(std::size_t bytes, const BufferPolicy& policy, bool large) noexcept {
    const auto page = large ? PortableAlignedBuffer::large_page_size
                            : PortableAlignedBuffer::system_page_size();
    const auto rounded = round_up(bytes, page);
    const auto alignment = std::max(policy.Alignment, page);
    // Each OS returns a page-aligned base, so at most this much slack is needed.
    const auto slack = alignment - page;
    if (rounded == 0 || rounded > max_extent - slack) {
        return {};
    }
    const auto extent = rounded + slack;
    bool numa = false;
#ifdef _WIN32
    void* base = reserve(extent, large, policy.PreferredNumaNode, numa);
#else
    void* base = reserve(extent, large);
#endif
    if (!base) {
        return {};
    }
    const auto address = reinterpret_cast<std::uintptr_t>(base);
    const auto prefix = (alignment - (address & (alignment - 1))) & (alignment - 1);
    auto* const data = static_cast<std::byte*>(base) + prefix;
#ifdef _WIN32
    // MEM_RELEASE needs the original reservation address even for an aligned slice.
    return {base, extent, data, numa};
#else
    // Keep ownership of any slack that the kernel could not unmap early.
    auto owned_extent = extent;
    if (prefix != 0 && ::munmap(base, prefix) == 0) {
        base = data;
        owned_extent -= prefix;
    }
    const auto suffix = slack - prefix;
    if (suffix != 0 && ::munmap(data + rounded, suffix) == 0) {
        owned_extent -= suffix;
    }
    if (policy.PreferredNumaNode) {
        numa = prefer_node(data, rounded, *policy.PreferredNumaNode);
    }
#ifdef MADV_HUGEPAGE
    if (!large && policy.PreferLargePages) {
        ::madvise(data, rounded, MADV_HUGEPAGE);
    }
#endif
    return {base, owned_extent, data, numa};
#endif
}

Region allocate_aligned(std::size_t bytes, std::size_t alignment) noexcept {
#ifdef _WIN32
    // VirtualAlloc also supplies the ordinary aligned storage on Windows.
    (void)bytes;
    (void)alignment;
    return {};
#else
    // Keep heap metadata and unrelated objects out of the pages we may lock.
    alignment = std::max(alignment, PortableAlignedBuffer::system_page_size());
    const auto extent = round_up(bytes, alignment);
    if (extent == 0) {
        return {};
    }
    auto* data = static_cast<std::byte*>(std::aligned_alloc(alignment, extent));
    if (data) {
        std::memset(data, 0, bytes);
    }
    return {data, 0, data, false};
#endif
}

bool lock_pages(void* address, std::size_t bytes) noexcept {
#ifdef _WIN32
    return ::VirtualLock(address, bytes) != FALSE;
#else
    if (::mlock(address, bytes) == 0) {
        return true;
    }
    ::munlock(address, bytes);
    return false;
#endif
}

void unlock_pages(void* address, std::size_t bytes) noexcept {
#ifdef _WIN32
    ::VirtualUnlock(address, bytes);
#else
    ::munlock(address, bytes);
#endif
}

void free_region(void* base, std::size_t extent) noexcept {
#ifdef _WIN32
    (void)extent;
    ::VirtualFree(base, 0, MEM_RELEASE);
#else
    if (extent == 0) {
        std::free(base);
    } else {
        ::munmap(base, extent);
    }
#endif
}

} // namespace detail
} // namespace numa_alloc
