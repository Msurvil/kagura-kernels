// SPDX-License-Identifier: MIT
#include <adl/affinity.hpp>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <new>
#if defined(_WIN32)
#include <malloc.h>
#endif

namespace {
std::atomic<std::size_t> allocations{0};

void* allocate(std::size_t size, std::size_t alignment = 0) {
    allocations.fetch_add(1, std::memory_order_relaxed);
    if (!size) size = 1;
    void* result{};
    if (!alignment) {
        result = std::malloc(size);
    } else {
#if defined(_WIN32)
        result = _aligned_malloc(size, alignment);
#else
        if (posix_memalign(&result, alignment, size) != 0) result = nullptr;
#endif
    }
    if (!result) throw std::bad_alloc();
    return result;
}

void free_aligned(void* ptr) noexcept {
#if defined(_WIN32)
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}
} // namespace

void* operator new(std::size_t n) { return allocate(n); }
void* operator new[](std::size_t n) { return allocate(n); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

void* operator new(std::size_t n, std::align_val_t a) {
    return allocate(n, static_cast<std::size_t>(a));
}
void* operator new[](std::size_t n, std::align_val_t a) {
    return allocate(n, static_cast<std::size_t>(a));
}
void operator delete(void* p, std::align_val_t) noexcept { free_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { free_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { free_aligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { free_aligned(p); }

int main() {
    const auto original = adl::current_affinity();
    unsigned id = 0;
    while (id < adl::cpu_mask::limit && !original.contains(id)) ++id;
    if (id == adl::cpu_mask::limit) return 1;
    const adl::topology t({{{id}, 1024}, {{id ^ 1u}, 512}});
    const auto before = allocations.load();
    for (unsigned i = 0; i < 1000; ++i) {
        const auto plan = t.plan(1);
        if (plan.workers.count() != 1 || !plan.reserved.contains(id ^ 1u)) return 1;
        adl::affinity_guard guard(plan.workers);
        if (!guard.active() || adl::current_affinity() != plan.workers) return 1;
        adl::affinity_guard rejected(plan.reserved);
        if (rejected.active() || rejected.error() != std::errc::invalid_argument) return 1;
        if ((i & 1u) && guard.restore()) return 1;
    }
    if (adl::current_affinity() != original) return 1;
    const auto count = allocations.load() - before;
    std::printf("C++ allocations in 1000 plan/apply/reject/restore cycles: %zu\n", count);
    return count == 0 ? 0 : 1;
}
