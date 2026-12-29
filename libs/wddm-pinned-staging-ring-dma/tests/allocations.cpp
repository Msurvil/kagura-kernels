// SPDX-License-Identifier: MIT
#include <wddm/staging_ring.hpp>

#include <array>
#include <cstdlib>
#include <iostream>
#include <new>

#ifdef _MSC_VER
#include <malloc.h>
#endif

namespace {
thread_local bool auditing = false;
thread_local std::size_t calls = 0;

void* allocate(std::size_t size, std::size_t alignment = 0) {
    if (auditing) {
        ++calls;
    }
    if (!size) {
        size = 1;
    }
    void* result = nullptr;
    if (!alignment) {
        result = std::malloc(size);
    } else {
#ifdef _MSC_VER
        result = _aligned_malloc(size, alignment);
#else
        if (posix_memalign(&result, alignment, size)) {
            result = nullptr;
        }
#endif
    }
    if (!result) {
        throw std::bad_alloc();
    }
    return result;
}

void free_aligned(void* ptr) noexcept {
#ifdef _MSC_VER
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}
} // namespace

void* operator new(std::size_t n) { return allocate(n); }
void* operator new[](std::size_t n) { return allocate(n); }
void* operator new(std::size_t n, std::align_val_t a) { return allocate(n, static_cast<std::size_t>(a)); }
void* operator new[](std::size_t n, std::align_val_t a) { return allocate(n, static_cast<std::size_t>(a)); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { free_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { free_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { free_aligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { free_aligned(p); }

int main() {
    std::array<std::byte, 128> dst{};
    std::array<std::byte, 16> src{};
    const wddm::Chunk batch[]{{src, 1}, {src, 17}, {src, 42}, {src, 83}};
    const auto small = std::span(batch).first<2>();
    wddm::HostRing ring(dst, {2, 33, 1});

    // Verify that the counter sees both ordinary and over-aligned calls.
    auditing = true;
    ::operator delete(::operator new(1));
    ::operator delete(::operator new(4096, std::align_val_t{4096}), std::align_val_t{4096});
    if (calls != 2) {
        return 1;
    }
    calls = 0;
    for (int i = 0; i < 10'000; ++i) {
        src.fill(static_cast<std::byte>(i & 255));
        const auto first = ring.try_submit(small);
        if (!first || !ring.try_submit(small) || ring.try_submit(small) || ring.ready(*first)) {
            return 1;
        }
        const auto last = ring.submit(batch);
        ring.wait(last);
        if (!ring.ready(*first) || dst[98] != src.back()) {
            return 1;
        }
    }
    ring.drain();
    auditing = false;
    std::cout << calls << " hot-path allocations\n";
    return calls == 0 ? 0 : 1;
}
