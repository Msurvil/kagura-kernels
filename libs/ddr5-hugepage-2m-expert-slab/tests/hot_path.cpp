// SPDX-License-Identifier: MIT
#include <ddr5/expert_slab.hpp>

#include "check.hpp"

#include <array>
#include <atomic>
#include <new>

#ifdef _WIN32
#include <malloc.h>
#endif

namespace {
std::atomic<std::size_t> allocations{};

void* allocate(std::size_t size) {
    ++allocations;
    if (void* p = std::malloc(size ? size : 1)) {
        return p;
    }
    throw std::bad_alloc();
}

void* aligned_allocate(std::size_t size, std::align_val_t alignment) {
    ++allocations;
    const auto align = static_cast<std::size_t>(alignment);
#ifdef _WIN32
    if (void* p = ::_aligned_malloc(size ? size : 1, align)) {
        return p;
    }
#else
    void* p = nullptr;
    if (::posix_memalign(&p, align, size ? size : 1) == 0) {
        return p;
    }
#endif
    throw std::bad_alloc();
}

void aligned_free(void* p) noexcept {
#ifdef _WIN32
    ::_aligned_free(p);
#else
    std::free(p);
#endif
}
} // namespace

void* operator new(std::size_t n) { return allocate(n); }
void* operator new[](std::size_t n) { return allocate(n); }
void* operator new(std::size_t n, std::align_val_t a) { return aligned_allocate(n, a); }
void* operator new[](std::size_t n, std::align_val_t a) { return aligned_allocate(n, a); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { aligned_free(p); }
void operator delete[](void* p, std::align_val_t) noexcept { aligned_free(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { aligned_free(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { aligned_free(p); }

int main() {
    constexpr std::size_t count = 127;
    ddr5::expert_slab slab({512, count, ddr5::huge_page_bytes});
    std::array<void*, count> slots{};
    const auto control = allocations.load();
    ::operator delete(::operator new(16));
    const auto before = allocations.load();
    CHECK(before == control + 1);
    const auto bytes = slab.mapped_bytes();
    for (int pass = 0; pass < 1000; ++pass) {
        for (auto& slot : slots) {
            slot = slab.try_allocate();
            CHECK(slot && slab.owns(slot));
        }
        CHECK(!slab.try_allocate() && slab.in_use() == count);
        for (auto* slot : slots) {
            CHECK(slab.deallocate(slot));
            CHECK(!slab.deallocate(slot));
        }
        CHECK(slab.in_use() == 0);
    }
    CHECK(slab.mapped_bytes() == bytes);
    CHECK(allocations.load() == before);
}
