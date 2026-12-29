#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

#include "check.hpp"

namespace lp = l2prefetch;

int main() {
#ifdef _WIN32
    SYSTEM_INFO info{};
    ::GetSystemInfo(&info);
    const std::size_t page = info.dwPageSize;
#else
    const auto page_size = ::sysconf(_SC_PAGESIZE);
    CHECK(page_size > 0);
    const auto page = static_cast<std::size_t>(page_size);
#endif
    constexpr std::size_t max_blocks = 70;
    const auto usable = (144 * max_blocks + page - 1) / page * page;
    const auto total = usable + 2 * page;
#ifdef _WIN32
    auto* base = static_cast<std::byte*>(::VirtualAlloc(nullptr, total, MEM_RESERVE, PAGE_NOACCESS));
    CHECK(base != nullptr);
    CHECK(::VirtualAlloc(base + page, usable, MEM_COMMIT, PAGE_READWRITE) == base + page);
#else
    auto* base = static_cast<std::byte*>(::mmap(nullptr, total, PROT_NONE,
                                               MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    CHECK(base != MAP_FAILED);
    CHECK(::mprotect(base + page, usable, PROT_READ | PROT_WRITE) == 0);
#endif
    // Only the middle range is accessible. Vary both the alignment and the
    // relationship between the stream length and maximum prefetch distance.
    const std::span region(base + page, usable);
    tests::fill(region);
    for (auto stride : lp::block_strides) {
        for (std::size_t blocks = 1; blocks <= max_blocks; ++blocks) {
            for (auto data : {region.first(blocks * stride), region.last(blocks * stride)}) {
                const auto expected = tests::reference(data);
                tests::every_setting([&](lp::Setting setting) {
                    CHECK(lp::stream(data, stride, setting) == expected);
                });
            }
        }
    }
#ifdef _WIN32
    CHECK(::VirtualFree(base, 0, MEM_RELEASE) != 0);
#else
    CHECK(::munmap(base, total) == 0);
#endif
}
