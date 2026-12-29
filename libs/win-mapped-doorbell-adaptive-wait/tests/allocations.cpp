// SPDX-License-Identifier: MIT
#include "doorbell/doorbell.hpp"

#include <cstdio>
#include <cstdlib>
#include <limits>
#include <new>
#ifdef _WIN32
#include <malloc.h>
#endif

namespace {
std::atomic<std::size_t> allocations{0};

void* checked(void* storage) {
    if (!storage) throw std::bad_alloc{};
    allocations.fetch_add(1, std::memory_order_relaxed);
    return storage;
}

void free_aligned(void* p) noexcept {
#ifdef _WIN32
    _aligned_free(p);
#else
    std::free(p);
#endif
}

doorbell::ProbeResult pending(void*) noexcept {
    return doorbell::ProbeResult::Pending;
}
} // namespace

void* operator new(std::size_t bytes) {
    return checked(std::malloc(bytes == 0 ? 1 : bytes));
}
void* operator new[](std::size_t bytes) { return ::operator new(bytes); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

void* operator new(std::size_t bytes, std::align_val_t align) {
    const auto a = static_cast<std::size_t>(align);
    if (bytes == 0) bytes = 1;
#ifdef _WIN32
    return checked(_aligned_malloc(bytes, a));
#else
    if (bytes > std::numeric_limits<std::size_t>::max() - (a - 1)) throw std::bad_alloc{};
    return checked(std::aligned_alloc(a, ((bytes + a - 1) / a) * a));
#endif
}
void* operator new[](std::size_t bytes, std::align_val_t align) {
    return ::operator new(bytes, align);
}
void operator delete(void* p, std::align_val_t) noexcept { free_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { free_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { free_aligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { free_aligned(p); }

int main() {
    using namespace doorbell;
    const auto initial = allocations.load();
    // Indirect calls keep the positive controls observable under optimization.
    void* (*volatile allocate)(std::size_t) = ::operator new;
    void* (*volatile allocate_aligned)(std::size_t, std::align_val_t) = ::operator new;
    ::operator delete(allocate(64));
    ::operator delete(allocate_aligned(64, std::align_val_t{64}), std::align_val_t{64});
    if (allocations.load() != initial + 2) return EXIT_FAILURE;

    const auto before = allocations.load();
    DoorbellSlot slot;
    AdaptiveWaiter waiter(slot, {}, {nullptr, pending, pending});
    for (std::uint64_t i = 1; i <= 100'000; ++i) {
        slot.publish(i, i);
        if (waiter.wait_until(i, 100) != WaitStatus::Ready) return EXIT_FAILURE;
        if (waiter.wait_until(i + 1, 0) != WaitStatus::Timeout) return EXIT_FAILURE;
    }
    if (waiter.wait_until(100'001, 1000) != WaitStatus::Timeout) return EXIT_FAILURE;
    const auto d = waiter.diagnostics();
    const auto delta = allocations.load() - before;
    std::printf("C++ allocations in 200001 waits and diagnostics = %zu\n", delta);
    return delta == 0 && d.latency.count == 200'001 && d.blocks == 100'001
               ? EXIT_SUCCESS : EXIT_FAILURE;
}
