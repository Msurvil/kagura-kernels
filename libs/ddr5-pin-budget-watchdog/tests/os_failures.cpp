#include <ddr5/pin_budget.hpp>

#include <cerrno>
#include <cstdio>
#include <sys/mman.h>

namespace {
bool fail_mapping{};
int locks{};
int unmaps{};
} // namespace

// Only this test executable redirects the library's Linux system calls.
// glibc redirects mmap to mmap64 with large-file support enabled.
#if defined(__GLIBC__) && defined(_FILE_OFFSET_BITS) && _FILE_OFFSET_BITS == 64
#define REAL_MAP __real_mmap64
#define WRAPPED_MAP __wrap_mmap64
#else
#define REAL_MAP __real_mmap
#define WRAPPED_MAP __wrap_mmap
#endif

extern "C" void* REAL_MAP(void*, std::size_t, int, int, int, off_t);
extern "C" int __real_munmap(void*, std::size_t);

extern "C" void* WRAPPED_MAP(void* addr, std::size_t len, int prot, int flags,
                             int fd, off_t offset) {
    if (fail_mapping) {
        errno = ENOMEM;
        return MAP_FAILED;
    }
    return REAL_MAP(addr, len, prot, flags, fd, offset);
}

extern "C" int __wrap_mlock(const void*, std::size_t) {
    ++locks;
    errno = EPERM;
    return -1;
}

extern "C" int __wrap_munmap(void* addr, std::size_t len) {
    const int result = __real_munmap(addr, len);
    if (result == 0) {
        ++unmaps;
    }
    return result;
}

int main() {
    using namespace ddr5;
    MockProbe probe({8 * gib, 6 * gib});
    Watchdog w(probe);
    {
        auto buffer = w.allocate(10);
        const auto s = w.stats();
        if (!buffer || buffer.decision().tier != Tier::pageable ||
            buffer.decision().reason != Reason::lock_failed || locks != 1 ||
            s.pinned_leases != 0 || s.pinned_bytes != 0 || s.pageable_leases != 1 ||
            s.pageable_bytes != buffer.charged_bytes()) {
            std::fputs("Failed lock did not transfer its charge to pageable memory\n", stderr);
            return 1;
        }
        buffer.data()[0] = std::byte{123};
    }
    fail_mapping = true;
    auto failed = w.allocate(10);
    const auto s = w.stats();
    if (failed || failed.decision().reason != Reason::allocation_failed ||
        s.pinned_leases || s.pageable_leases || s.pinned_bytes || s.pageable_bytes ||
        locks != 1 || unmaps != 1) {
        std::fputs("Failed mapping or unbalanced mapping cleanup\n", stderr);
        return 1;
    }
    return 0;
}
