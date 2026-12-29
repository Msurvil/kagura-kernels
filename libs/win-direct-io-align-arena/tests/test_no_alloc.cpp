#include "check.hpp"
#include "direct_io/direct_slice_planner.hpp"

#include <atomic>
#include <cstdlib>
#include <new>
#include <utility>

#ifdef _WIN32
#include <malloc.h>
#endif

namespace {
std::atomic<std::size_t> calls{0};
}

#ifdef ARENA_WRAP_HEAP
// Count direct calls from linked objects as well as the C++ allocation forms.
extern "C" {
void* __real_malloc(std::size_t);
void* __real_calloc(std::size_t, std::size_t);
void* __real_realloc(void*, std::size_t);
int __real_posix_memalign(void**, std::size_t, std::size_t);
void* __real_aligned_alloc(std::size_t, std::size_t);

void* __wrap_malloc(std::size_t size) {
    ++calls;
    return __real_malloc(size);
}
void* __wrap_calloc(std::size_t count, std::size_t size) {
    ++calls;
    return __real_calloc(count, size);
}
void* __wrap_realloc(void* ptr, std::size_t size) {
    ++calls;
    return __real_realloc(ptr, size);
}
int __wrap_posix_memalign(void** ptr, std::size_t alignment, std::size_t size) {
    ++calls;
    return __real_posix_memalign(ptr, alignment, size);
}
void* __wrap_aligned_alloc(std::size_t alignment, std::size_t size) {
    ++calls;
    return __real_aligned_alloc(alignment, size);
}
}
#endif

void* operator new(std::size_t size) {
    ++calls;
    if (auto* ptr = std::malloc(size == 0 ? 1 : size)) {
        return ptr;
    }
    throw std::bad_alloc{};
}

void* operator new(std::size_t size, std::align_val_t alignment) {
    ++calls;
    const auto align = static_cast<std::size_t>(alignment);
    size = size == 0 ? 1 : size;
#ifdef _WIN32
    if (auto* ptr = ::_aligned_malloc(size, align)) {
        return ptr;
    }
#else
    void* ptr = nullptr;
    if (::posix_memalign(&ptr, align, size) == 0) {
        return ptr;
    }
#endif
    throw std::bad_alloc{};
}

void* operator new[](std::size_t size) { return ::operator new(size); }
void* operator new[](std::size_t size, std::align_val_t a) { return ::operator new(size, a); }
void operator delete(void* ptr) noexcept { std::free(ptr); }
void operator delete[](void* ptr) noexcept { ::operator delete(ptr); }
void operator delete(void* ptr, std::size_t) noexcept { ::operator delete(ptr); }
void operator delete[](void* ptr, std::size_t) noexcept { ::operator delete(ptr); }
void operator delete(void* ptr, std::align_val_t) noexcept {
#ifdef _WIN32
    ::_aligned_free(ptr);
#else
    std::free(ptr);
#endif
}
void operator delete[](void* ptr, std::align_val_t a) noexcept { ::operator delete(ptr, a); }
void operator delete(void* ptr, std::size_t, std::align_val_t a) noexcept { ::operator delete(ptr, a); }
void operator delete[](void* ptr, std::size_t, std::align_val_t a) noexcept { ::operator delete(ptr, a); }

int main() {
    using namespace direct_io;
    const auto initial = calls.load();
    AlignedIoArena arena(65536, 2);
    const auto baseline = calls.load();
    CHECK(baseline > initial);
    for (std::size_t i = 0; i < 100000; ++i) {
        auto block = arena.try_acquire();
        auto view = DirectSlicePlanner::try_acquire(arena, i, 12345, i % 2 ? 512 : 4096);
        CHECK(block && view && arena.available() == 0);
        auto moved = std::move(view);
        moved.payload().front() = std::byte{12};
        CHECK(moved.raw()[moved.head_pad()] == std::byte{12});
        CHECK(!arena.try_acquire());
        CHECK(DirectSlicePlanner::try_acquire(arena, i, 1).error() == SliceError::exhausted);
        CHECK(DirectSlicePlanner::try_acquire(arena, i, 65537).error() == SliceError::block_too_small);
        CHECK(DirectSlicePlanner::try_acquire(arena, i, 0));
        CHECK(!DirectSlicePlanner::try_acquire(arena, i, 10, 3));
        moved.reset();
    }
    CHECK(arena.available() == 2);
    CHECK(calls.load() == baseline);
}
