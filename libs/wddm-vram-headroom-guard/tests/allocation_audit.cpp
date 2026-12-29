#include <wddm_vram/guard.hpp>

#include "test.hpp"

#include <limits>
#include <new>
#ifdef _WIN32
#include <malloc.h>
#endif

namespace {
// This executable is single-threaded and has its own replacement allocation functions.
std::size_t calls = 0;

void* allocate(std::size_t size) {
    ++calls;
    if (auto* ptr = std::malloc(size == 0 ? 1 : size)) {
        return ptr;
    }
    throw std::bad_alloc{};
}

void* allocate_aligned(std::size_t size, std::align_val_t alignment) {
    ++calls;
    const auto unit = static_cast<std::size_t>(alignment);
    size = size == 0 ? 1 : size;
#ifdef _WIN32
    auto* ptr = _aligned_malloc(size, unit);
#else
    if (size > std::numeric_limits<std::size_t>::max() - (unit - 1)) {
        throw std::bad_alloc{};
    }
    auto* ptr = std::aligned_alloc(unit, (size + unit - 1) / unit * unit);
#endif
    if (ptr) {
        return ptr;
    }
    throw std::bad_alloc{};
}

void free_aligned(void* ptr) noexcept {
#ifdef _WIN32
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}
} // namespace

void* operator new(std::size_t n) { return allocate(n); }
void* operator new[](std::size_t n) { return allocate(n); }
void* operator new(std::size_t n, std::align_val_t a) { return allocate_aligned(n, a); }
void* operator new[](std::size_t n, std::align_val_t a) { return allocate_aligned(n, a); }
void* operator new(std::size_t n, const std::nothrow_t&) noexcept {
    try { return allocate(n); } catch (...) { return nullptr; }
}
void* operator new[](std::size_t n, const std::nothrow_t& t) noexcept {
    return ::operator new(n, t);
}
void* operator new(std::size_t n, std::align_val_t a, const std::nothrow_t&) noexcept {
    try { return allocate_aligned(n, a); } catch (...) { return nullptr; }
}
void* operator new[](std::size_t n, std::align_val_t a, const std::nothrow_t& t) noexcept {
    return ::operator new(n, a, t);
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
    using namespace wddm_vram;
    const auto baseline = calls;
    ::operator delete(::operator new(1));
    ::operator delete[](::operator new[](64, std::align_val_t{64}), std::align_val_t{64});
    CHECK(calls == baseline + 2);

    const auto start = calls;
    constexpr auto full = Budget::from_mib(24576);
    constexpr Reservations live{18000, 256, 128, 512, 64};
    constexpr Reservations request{.scratch_mib = 512};
    for (int cycle = 0; cycle < 10000; ++cycle) {
        auto guard = Guard::create({.stable_samples = 1}, live);
        CHECK(guard);
        CHECK(guard->check(full).status == Status::ready);
        CHECK(guard->try_reserve(full, request).status == Status::ready);
        CHECK(guard->release(request));
        CHECK(guard->poll({}).status == Status::blocked);
        const auto pressure = guard->poll(Budget::from_mib(19536));
        CHECK(pressure.actions().size() == 3);
        for (const auto action : pressure.actions()) {
            CHECK(guard->confirm_shrink(action));
        }
        for (int i = 0; i < 4; ++i) {
            CHECK(guard->poll(full).status == Status::regrown);
        }
        CHECK(guard->current() == live);
        guard->forget_regrowth();
    }
    CHECK(calls == start);
    std::puts("10000 complete shrink and recovery cycles, zero C++ allocations");
}
