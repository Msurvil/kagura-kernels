// SPDX-License-Identifier: MIT
#include <ddr5/expert_slab.hpp>

#include "check.hpp"

#include <cerrno>
#include <stdexcept>
#include <system_error>
#include <sys/mman.h>

namespace {
using namespace ddr5;

// Only interpose the executable's direct calls. The library has no test hooks.
struct audit {
    std::size_t ceiling{huge_page_bytes};
    std::size_t reject_above{huge_page_bytes};
    int explicit_attempts{};
    int anonymous_attempts{};
    int hints{};
    int releases{};
    bool deny_advice{};
    void* live{};
    std::size_t bytes{};
} calls;

constexpr slab_options request{128, 10, huge_page_bytes, 64, page_policy::prefer_huge, 1};
} // namespace

extern "C" {
void* __real_mmap(void*, std::size_t, int, int, int, off_t);
int __real_madvise(void*, std::size_t, int);
int __real_munmap(void*, std::size_t);

void* __wrap_mmap(void* address, std::size_t bytes, int prot, int flags, int fd, off_t offset) {
    CHECK(!calls.live && bytes <= calls.ceiling);
    if (flags & MAP_HUGETLB) {
        ++calls.explicit_attempts;
        CHECK(((flags >> MAP_HUGE_SHIFT) & MAP_HUGE_MASK) == 21);
        CHECK(bytes % huge_page_bytes == 0);
        errno = EPERM;
        return MAP_FAILED;
    }
    ++calls.anonymous_attempts;
    if (bytes > calls.reject_above) {
        errno = ENOMEM;
        return MAP_FAILED;
    }
    void* p = __real_mmap(address, bytes, prot, flags, fd, offset);
    CHECK(p != MAP_FAILED);
    calls.live = p;
    calls.bytes = bytes;
    return p;
}

int __wrap_madvise(void* address, std::size_t bytes, int advice) {
    CHECK(address == calls.live && calls.bytes == bytes);
    if (advice == MADV_HUGEPAGE) {
        ++calls.hints;
        if (calls.deny_advice) {
            errno = EINVAL;
            return -1;
        }
    }
    return __real_madvise(address, bytes, advice);
}

int __wrap_munmap(void* address, std::size_t bytes) {
    CHECK(address == calls.live && calls.bytes == bytes);
    CHECK(__real_munmap(address, bytes) == 0);
    ++calls.releases;
    calls.live = nullptr;
    return 0;
}
} // extern "C"

int main() {
    calls.deny_advice = true;
    {
        expert_slab slab(request);
        CHECK(slab.backend() == page_backend::base);
        CHECK(calls.explicit_attempts == 1 && calls.anonymous_attempts == 1 && calls.hints == 1);
        CHECK(calls.live && calls.bytes == slab.mapped_bytes());
        for (int i = 0; i < 1000; ++i) {
            auto* slot = slab.try_allocate();
            CHECK(slot && slab.deallocate(slot));
        }
        CHECK(calls.anonymous_attempts == 1 && calls.releases == 0);
    }
    CHECK(!calls.live && calls.releases == 1);

    calls = {};
    calls.reject_above = plan_slab(request).minimum_bytes;
    {
        expert_slab slab(request);
        CHECK(slab.backend() == page_backend::base);
        CHECK(slab.mapped_bytes() == calls.reject_above);
        CHECK(calls.explicit_attempts == 1 && calls.anonymous_attempts == 2);
    }
    CHECK(!calls.live && calls.releases == 1);

    calls = {};
    calls.reject_above = 0;
    expect_throw<std::system_error>([] { expert_slab slab(request); });
    CHECK(!calls.live && calls.releases == 0 && calls.anonymous_attempts == 2);

    calls = {};
    auto tight = request;
    tight.byte_ceiling = calls.ceiling = plan_slab(request).minimum_bytes;
    {
        expert_slab slab(tight);
        CHECK(calls.explicit_attempts == 0 && calls.anonymous_attempts == 1);
        CHECK(slab.mapped_bytes() == calls.ceiling);
    }
    CHECK(!calls.live && calls.releases == 1);
    --tight.byte_ceiling;
    expect_throw<std::length_error>([&] { expert_slab slab(tight); });
    CHECK(calls.explicit_attempts == 0 && calls.anonymous_attempts == 1);
}
