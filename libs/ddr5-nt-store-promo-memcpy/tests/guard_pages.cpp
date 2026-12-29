#include "test_support.hpp"

#include <cstring>

#if defined(_WIN32)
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

namespace test {
namespace {

std::size_t page_size() {
#if defined(_WIN32)
    SYSTEM_INFO info{};
    GetSystemInfo(&info);
    return info.dwPageSize;
#else
    const auto size = sysconf(_SC_PAGESIZE);
    require(size > 0, "sysconf failed");
    return static_cast<std::size_t>(size);
#endif
}

// Only the middle page is accessible. A single overread or overwrite across
// a page boundary faults even when SIMD intrinsics are uninstrumented.
class GuardedPage {
public:
    explicit GuardedPage(std::size_t size) : size_(size) {
#if defined(_WIN32)
        base_ = static_cast<std::byte*>(VirtualAlloc(nullptr, size_ * 3, MEM_RESERVE, PAGE_NOACCESS));
        require(base_ != nullptr, "VirtualAlloc failed");
#else
        void* region = mmap(nullptr, size_ * 3, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        require(region != MAP_FAILED, "mmap failed");
        base_ = static_cast<std::byte*>(region);
#endif
    }

    GuardedPage(const GuardedPage&) = delete;
    GuardedPage& operator=(const GuardedPage&) = delete;

    ~GuardedPage() {
#if defined(_WIN32)
        VirtualFree(base_, 0, MEM_RELEASE);
#else
        munmap(base_, size_ * 3);
#endif
    }

    std::byte* open() {
        auto* page = base_ + size_;
#if defined(_WIN32)
        require(VirtualAlloc(page, size_, MEM_COMMIT, PAGE_READWRITE) == page, "commit failed");
#else
        require(mprotect(page, size_, PROT_READ | PROT_WRITE) == 0, "mprotect failed");
#endif
        return page;
    }

    void read_only() {
#if defined(_WIN32)
        DWORD old{};
        require(VirtualProtect(base_ + size_, size_, PAGE_READONLY, &old) != 0,
                "VirtualProtect failed");
#else
        require(mprotect(base_ + size_, size_, PROT_READ) == 0, "mprotect failed");
#endif
    }

private:
    std::size_t size_;
    std::byte* base_ = nullptr;
};

} // namespace

void guard_pages() {
    const auto page = page_size();
    GuardedPage source(page), destination(page);
    auto* src = source.open();
    auto* dst = destination.open();
    for (std::size_t i = 0; i < page; ++i) {
        src[i] = static_cast<std::byte>(i % 251);
    }
    source.read_only();
    for (auto [name, copy] : copiers) {
        for (std::size_t n = 1; n <= page; ++n) {
            const auto end = page - n;
            for (auto* in : {src, src + end}) {
                for (auto* out : {dst, dst + end}) {
                    std::memset(out, 0xff, n);
                    copy(out, in, n);
                    require(std::memcmp(out, in, n) == 0, name);
                }
            }
        }
    }
}

} // namespace test
