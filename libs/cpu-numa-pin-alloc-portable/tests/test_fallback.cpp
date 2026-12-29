#include "check.hpp"
#include <numa_alloc/portable_aligned_buffer.hpp>

#include <limits>

#ifndef _WIN32
#include <sys/mman.h>
#include <sys/resource.h>
#endif

int main() {
    using numa_alloc::FallbackReason;
    using numa_alloc::PortableAlignedBuffer;
    constexpr auto invalid_node = std::numeric_limits<std::uint32_t>::max();
    PortableAlignedBuffer misplaced(8181, {.PreferredNumaNode = invalid_node});
    CHECK(!misplaced.numa_preference_applied());
    CHECK(misplaced.fallback_reason() == FallbackReason::NumaPreferenceFailed);

#ifndef _WIN32
    rlimit original{};
    CHECK(::getrlimit(RLIMIT_MEMLOCK, &original) == 0);
    const rlimit restricted{0, original.rlim_max};
    CHECK(::setrlimit(RLIMIT_MEMLOCK, &restricted) == 0);
    // Privileged processes and sanitizer interceptors may accept locks even at zero.
    const bool can_lock = ::mlock(misplaced.data(), misplaced.size()) == 0;
    if (can_lock) {
        CHECK(::munlock(misplaced.data(), misplaced.size()) == 0);
    }
    PortableAlignedBuffer limited(8181, {.LockInRam = true, .PreferredNumaNode = invalid_node});
    CHECK(::setrlimit(RLIMIT_MEMLOCK, &original) == 0);
    CHECK(limited.is_locked() == can_lock);
    CHECK(numa_alloc::has_reason(limited.fallback_reason(), FallbackReason::LockFailed) == !can_lock);
    CHECK(numa_alloc::has_reason(limited.fallback_reason(), FallbackReason::NumaPreferenceFailed));
    std::printf("With zero lock limit, lock %s\n", can_lock ? "accepted" : "denied");
#endif

    PortableAlignedBuffer combined(PortableAlignedBuffer::large_page_size + 7,
        {.PreferLargePages = true, .LockInRam = true, .PreferredNumaNode = invalid_node,
         .Alignment = 65536});
    CHECK(numa_alloc::has_reason(combined.fallback_reason(), FallbackReason::NumaPreferenceFailed));
    CHECK(!combined.numa_preference_applied() && combined.actual_alignment() >= 65536);
    combined.bytes().back() = std::byte{123};
    combined.prefault_pages();
    CHECK(combined.bytes().back() == std::byte{123});
    std::printf("Combined request: large=%d locked=%d\n", combined.is_large_page(), combined.is_locked());
}
