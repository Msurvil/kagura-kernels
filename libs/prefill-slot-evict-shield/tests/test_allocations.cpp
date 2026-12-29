#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <malloc.h>
#endif

#include "check.hpp"

#include <cstdlib>
#include <limits>
#include <new>

namespace test {

// This executable is single threaded. Count all allocations, including setup,
// so the assertion can also verify that replacement new is active.
std::size_t calls = 0;

void* allocate(std::size_t bytes, std::size_t alignment = 0) {
    ++test::calls;
    if (bytes == 0) {
        bytes = 1;
    }
    void* memory = nullptr;
    if (alignment == 0) {
        memory = std::malloc(bytes);
    } else {
#ifdef _WIN32
        memory = _aligned_malloc(bytes, alignment);
#else
        if (bytes <= (std::numeric_limits<std::size_t>::max)() - (alignment - 1)) {
            const auto rounded = (bytes + alignment - 1) / alignment * alignment;
            memory = std::aligned_alloc(alignment, rounded);
        }
#endif
    }
    if (!memory) {
        throw std::bad_alloc();
    }
    return memory;
}

void release_aligned(void* memory) noexcept {
#ifdef _WIN32
    _aligned_free(memory);
#else
    std::free(memory);
#endif
}

}  // namespace test

void* operator new(std::size_t n) { return test::allocate(n); }
void* operator new[](std::size_t n) { return test::allocate(n); }
void* operator new(std::size_t n, std::align_val_t a) {
    return test::allocate(n, static_cast<std::size_t>(a));
}
void* operator new[](std::size_t n, std::align_val_t a) {
    return test::allocate(n, static_cast<std::size_t>(a));
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { test::release_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { test::release_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { test::release_aligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { test::release_aligned(p); }

int main() {
    using namespace evict_shield;
    const auto before = test::calls;
    SlotManager manager({128, 90, 8});
    const auto start = test::calls;
    CHECK(start > before);
    for (RequestId request = 0; request < 100; ++request) {
        CHECK(manager.EnterPrefill(request, 1024));
        for (std::size_t i = 0; i < 1024; ++i) {
            const auto id = 1000 + request * 1024 + i;
            const auto result = manager.PrefillStep(id, i);
            CHECK(result.status == Status::Inserted);
            CHECK(manager.Lookup(id) == result.slot);
            CHECK(manager.Pin(result.slot));
            CHECK(manager.Inspect(result.slot)->pins == 1);
            CHECK(manager.Unpin(result.slot));
        }
        CHECK(manager.ExitPrefill());
        for (ExpertId id = 0; id < 128; ++id) {
            CHECK(manager.DecodeStep(id).slot != no_slot);
            CHECK(manager.DecodeStep(id).status == Status::Hit);
        }
        CHECK(manager.Erase(127));
        CHECK(manager.CheckInvariants());
    }
    CHECK(test::calls == start);
}
