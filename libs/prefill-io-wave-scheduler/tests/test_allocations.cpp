#include "support.hpp"

#include <array>
#include <limits>
#include <new>

#if defined(_MSC_VER)
#include <malloc.h>
#endif

namespace test {

std::size_t calls{};

void* allocate(std::size_t bytes, std::size_t alignment = 0) {
    ++test::calls;
    bytes = bytes ? bytes : 1;
    void* ptr = nullptr;
    if (alignment == 0) {
        ptr = std::malloc(bytes);
    } else {
#if defined(_MSC_VER)
        ptr = _aligned_malloc(bytes, alignment);
#else
        const auto pad = alignment - 1;
        if (bytes <= std::numeric_limits<std::size_t>::max() - pad) {
            ptr = std::aligned_alloc(alignment, (bytes + pad) & ~pad);
        }
#endif
    }
    if (!ptr) {
        throw std::bad_alloc{};
    }
    return ptr;
}

void free_aligned(void* ptr) noexcept {
#if defined(_MSC_VER)
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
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
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { test::free_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { test::free_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { test::free_aligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { test::free_aligned(p); }

int main() {
    using namespace prefill_io;
    std::array<Expert, 512> layer{};
    const auto initial = test::calls;
    WaveScheduler plan(layer.size());
    TimelineEvaluator sim(layer.size());
    const auto before = test::calls;
    CHECK(before > initial);
    test::Generator rng{0x3bd709f1};
    for (int pass = 0; pass < 100; ++pass) {
        for (auto& expert : layer) {
            expert = {rng.next(512), 1u + rng.next(100), rng.next(5) == 0, rng.next(4) == 0};
        }
        CHECK(plan.plan(layer, {1000, 8}) == Status::Ok);
        for (const auto policy : {Policy::Sequential, Policy::IdPrefetch, Policy::Waves}) {
            CHECK(sim.evaluate(plan, {3, 500, 700}, policy) == Status::Ok);
            CHECK(sim.metrics().makespan_ns > 0);
        }
        CHECK(plan.plan(layer, {}) == Status::NoReadSlots);
        CHECK(sim.evaluate(plan, {3, 500, 700}, Policy::Waves) == Status::NoReadSlots);
    }
    CHECK(test::calls == before);
}
