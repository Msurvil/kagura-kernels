#include "check.hpp"
#include "llc_scratch/pool.hpp"

#include <array>
#include <atomic>
#include <cstdlib>
#include <limits>
#include <new>

#ifdef _WIN32
#include <malloc.h>
#endif

namespace test {

constinit std::atomic<std::size_t> calls{};
constinit std::atomic<std::size_t> live{};

void* allocate(std::size_t bytes, std::size_t alignment = 0) {
    ++test::calls;
    bytes = bytes ? bytes : 1;
    void* p = nullptr;
    if (alignment == 0) {
        p = std::malloc(bytes);
    } else {
#ifdef _WIN32
        p = _aligned_malloc(bytes, alignment);
#else
        const auto pad = (std::size_t{0} - bytes) & (alignment - 1);
        if (bytes <= (std::numeric_limits<std::size_t>::max)() - pad) {
            p = std::aligned_alloc(alignment, bytes + pad);
        }
#endif
    }
    if (!p) {
        throw std::bad_alloc{};
    }
    ++test::live;
    return p;
}

void release(void* p, bool aligned = false) noexcept {
    if (p) {
        --test::live;
#ifdef _WIN32
        if (aligned) {
            _aligned_free(p);
            return;
        }
#else
        (void)aligned;
#endif
        std::free(p);
    }
}

} // namespace test

void* operator new(std::size_t n) { return test::allocate(n); }
void* operator new[](std::size_t n) { return test::allocate(n); }
void* operator new(std::size_t n, std::align_val_t a) {
    return test::allocate(n, static_cast<std::size_t>(a));
}
void* operator new[](std::size_t n, std::align_val_t a) {
    return test::allocate(n, static_cast<std::size_t>(a));
}
void* operator new(std::size_t n, const std::nothrow_t&) noexcept {
    try { return ::operator new(n); } catch (...) { return nullptr; }
}
void* operator new[](std::size_t n, const std::nothrow_t&) noexcept {
    try { return ::operator new[](n); } catch (...) { return nullptr; }
}
void* operator new(std::size_t n, std::align_val_t a, const std::nothrow_t&) noexcept {
    try { return ::operator new(n, a); } catch (...) { return nullptr; }
}
void* operator new[](std::size_t n, std::align_val_t a, const std::nothrow_t&) noexcept {
    try { return ::operator new[](n, a); } catch (...) { return nullptr; }
}
void operator delete(void* p) noexcept { test::release(p); }
void operator delete[](void* p) noexcept { test::release(p); }
void operator delete(void* p, std::size_t) noexcept { test::release(p); }
void operator delete[](void* p, std::size_t) noexcept { test::release(p); }
void operator delete(void* p, std::align_val_t) noexcept { test::release(p, true); }
void operator delete[](void* p, std::align_val_t) noexcept { test::release(p, true); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { test::release(p, true); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { test::release(p, true); }
void operator delete(void* p, const std::nothrow_t&) noexcept { test::release(p); }
void operator delete[](void* p, const std::nothrow_t&) noexcept { test::release(p); }
void operator delete(void* p, std::align_val_t, const std::nothrow_t&) noexcept {
    test::release(p, true);
}
void operator delete[](void* p, std::align_val_t, const std::nothrow_t&) noexcept {
    test::release(p, true);
}

int main() {
    using namespace llc_scratch;
    const auto baseline = test::live.load();
    {
        constexpr std::array<CoreLocation, 1> locations{{{0, 0}}};
        PerCoreScratchPool pool(locations, 4096);
        CHECK(test::live.load() >= baseline + 2);
        WorkerBinding binding(pool.worker(0));
        const auto before = test::calls.load();
        unsigned sum = 0;
        for (unsigned round = 0; round < 10000; ++round) {
            auto& arena = *WorkerBinding::current();
            auto input = arena.alloc<unsigned>(32);
            CHECK(input);
            input.data[0] = round;
            {
                ScratchFrame outer(arena);
                auto route = arena.alloc<unsigned>(64, 256);
                CHECK(route);
                route.data[0] = input.data[0];
                ScratchFrame inner(arena);
                auto tmp = arena.alloc<float>(512);
                CHECK(tmp);
                tmp.data[0] = static_cast<float>(route.data[0]);
                sum += static_cast<unsigned>(tmp.data[0]);
                CHECK(arena.alloc<float>(4096).error == ScratchError::exhausted);
                CHECK(arena.reset_round() == ScratchError::frame_active);
            }
            CHECK(arena.reset_round() == ScratchError::none);
        }
        CHECK(sum == 49995000);
        CHECK(test::calls.load() == before);
    }
    CHECK(test::live.load() == baseline);
}
