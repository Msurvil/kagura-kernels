#include "check.hpp"
#include <numa_alloc/portable_aligned_buffer.hpp>

#ifndef _WIN32
#include <linux/mempolicy.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

int main() {
    using numa_alloc::FallbackReason;
    using numa_alloc::PortableAlignedBuffer;
    constexpr auto huge = PortableAlignedBuffer::large_page_size;
    for (unsigned bits = 0; bits < 8; ++bits) {
        numa_alloc::BufferPolicy policy;
        policy.PreferLargePages = (bits & 1) != 0;
        policy.LockInRam = (bits & 2) != 0;
        if (bits & 4) {
            policy.PreferredNumaNode = 0;
        }
        policy.Alignment = 2 * huge;
        PortableAlignedBuffer buffer(huge + 1, policy);
        const auto reasons = buffer.fallback_reason();
        const bool no_large = numa_alloc::has_reason(reasons, FallbackReason::LargePagesUnavailable);
        const bool lost_large = numa_alloc::has_reason(reasons, FallbackReason::LargePageLockFailed);
        const bool no_pin = numa_alloc::has_reason(reasons, FallbackReason::LockFailed);
        const bool no_node = numa_alloc::has_reason(reasons, FallbackReason::NumaPreferenceFailed);
        CHECK(!(no_large && lost_large));
        CHECK(!lost_large || policy.LockInRam);
        CHECK(buffer.is_large_page() == (policy.PreferLargePages && !no_large && !lost_large));
        CHECK(buffer.is_locked() == (policy.LockInRam && !no_pin));
        CHECK(buffer.numa_preference_applied() == (policy.PreferredNumaNode.has_value() && !no_node));
        CHECK(policy.PreferLargePages || (!no_large && !lost_large));
        CHECK(policy.LockInRam || !no_pin);
        CHECK(policy.PreferredNumaNode || !no_node);
        CHECK(!buffer.is_large_page() || !no_pin);
        CHECK(buffer.actual_alignment() >= policy.Alignment);
#if !defined(_WIN32) && defined(SYS_get_mempolicy)
        if (buffer.numa_preference_applied()) {
            unsigned long mask[4096 / sizeof(unsigned long)]{};
            int mode = -1;
            // Policy queries may be disabled independently of mbind.
            if (::syscall(SYS_get_mempolicy, &mode, mask, sizeof(mask) * 8,
                          buffer.data(), MPOL_F_ADDR) == 0) {
                CHECK(mode == MPOL_PREFERRED);
                CHECK(mask[0] == 1UL);
            }
        }
#endif
        if (bits == 0) {
            CHECK(reasons == FallbackReason::None);
        }
        buffer.bytes().back() = std::byte{99};
        buffer.prefault_pages();
        CHECK(buffer.bytes().back() == std::byte{99});
    }
}
