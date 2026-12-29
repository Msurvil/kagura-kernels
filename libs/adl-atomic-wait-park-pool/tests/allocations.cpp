#include <adl/atomic_wait_park_pool.hpp>

#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <new>

#if defined(_WIN32)
#include <malloc.h>
#endif

namespace {
constinit std::atomic<std::size_t> allocations{};

void* allocate(std::size_t n, std::size_t alignment = 0) noexcept {
    allocations.fetch_add(1, std::memory_order_relaxed);
    if (n == 0) {
        n = 1;
    }
    if (alignment == 0) {
        return std::malloc(n);
    }
#if defined(_WIN32)
    return _aligned_malloc(n, alignment);
#else
    const auto mask = alignment - 1;
    if (n > std::numeric_limits<std::size_t>::max() - mask) {
        return nullptr;
    }
    return std::aligned_alloc(alignment, (n + mask) & ~mask);
#endif
}

void free_aligned(void* p) noexcept {
#if defined(_WIN32)
    _aligned_free(p);
#else
    std::free(p);
#endif
}

void* checked(void* p) {
    if (!p) {
        throw std::bad_alloc();
    }
    return p;
}
} // namespace

// Replace the process-wide C++ allocation functions in this executable only.
void* operator new(std::size_t n) { return checked(allocate(n)); }
void* operator new[](std::size_t n) { return checked(allocate(n)); }
void* operator new(std::size_t n, std::align_val_t a) {
    return checked(allocate(n, static_cast<std::size_t>(a)));
}
void* operator new[](std::size_t n, std::align_val_t a) {
    return checked(allocate(n, static_cast<std::size_t>(a)));
}
void* operator new(std::size_t n, const std::nothrow_t&) noexcept { return allocate(n); }
void* operator new[](std::size_t n, const std::nothrow_t&) noexcept { return allocate(n); }
void* operator new(std::size_t n, std::align_val_t a, const std::nothrow_t&) noexcept {
    return allocate(n, static_cast<std::size_t>(a));
}
void* operator new[](std::size_t n, std::align_val_t a, const std::nothrow_t&) noexcept {
    return allocate(n, static_cast<std::size_t>(a));
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, const std::nothrow_t&) noexcept { std::free(p); }
void operator delete[](void* p, const std::nothrow_t&) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { free_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { free_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { free_aligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { free_aligned(p); }
void operator delete(void* p, std::align_val_t, const std::nothrow_t&) noexcept { free_aligned(p); }
void operator delete[](void* p, std::align_val_t, const std::nothrow_t&) noexcept { free_aligned(p); }

int main() {
    adl::atomic_wait_park_pool p(3);
    const auto baseline = allocations.load();
    p.dispatch([](std::size_t) {
        ::operator delete(::operator new(16));
        constexpr auto alignment = std::align_val_t{64};
        ::operator delete[](::operator new[](64, alignment), alignment);
    });
    if (allocations.load() - baseline < 2 * p.size()) {
        std::fputs("worker allocations were not detected\n", stderr);
        return 1;
    }

    std::array<unsigned, 3> calls{};
    const auto task = [&](std::size_t index) { ++calls[index]; };
    const auto before = allocations.load();
    for (unsigned i = 0; i < 100; ++i) {
        p.begin_round();
        for (unsigned j = 0; j < 100; ++j) {
            p.dispatch(task);
        }
        p.end_round();
        p.dispatch(task);
    }
    const auto delta = allocations.load() - before;
    std::printf("C++ allocations across 10,100 dispatches and 100 rounds: %zu\n", delta);
    for (auto count : calls) {
        if (count != 10'100) {
            return 1;
        }
    }
    return delta == 0 ? 0 : 1;
}
