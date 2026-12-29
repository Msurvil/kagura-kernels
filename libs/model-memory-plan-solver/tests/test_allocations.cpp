#include "support.hpp"

#include <cstring>
#include <new>

namespace test {
std::size_t allocations = 0;

void* allocate(std::size_t bytes) {
    ++allocations;
    if (void* p = std::malloc(bytes ? bytes : 1)) return p;
    throw std::bad_alloc();
}

void* aligned(std::size_t bytes, std::align_val_t alignment) {
    const auto a = static_cast<std::size_t>(alignment);
    if (bytes > std::numeric_limits<std::size_t>::max() - a - sizeof(void*)) throw std::bad_alloc();
    auto space = bytes + a;
    void* base = test::allocate(space + sizeof(void*));
    void* ptr = static_cast<char*>(base) + sizeof(void*);
    std::align(a, bytes, ptr, space);
    std::memcpy(static_cast<char*>(ptr) - sizeof(void*), &base, sizeof(void*));
    return ptr;
}

void release(void* ptr) noexcept {
    if (!ptr) return;
    void* base;
    std::memcpy(&base, static_cast<char*>(ptr) - sizeof(void*), sizeof(void*));
    std::free(base);
}
} // namespace test

void* operator new(std::size_t n) { return test::allocate(n); }
void* operator new[](std::size_t n) { return test::allocate(n); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void* operator new(std::size_t n, std::align_val_t a) { return test::aligned(n, a); }
void* operator new[](std::size_t n, std::align_val_t a) { return test::aligned(n, a); }
void operator delete(void* p, std::align_val_t) noexcept { test::release(p); }
void operator delete[](void* p, std::align_val_t) noexcept { test::release(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { test::release(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { test::release(p); }

int main() {
    using namespace mem_plan;
    auto p = test::fixture();
    p.model.layers.assign(7, {64 * MiB, 4096, 8, 16 * MiB, 2});
    p.hardware = {512 * MiB, GiB, 520 * MiB, 8 * MiB, 32 * MiB, 256 * MiB};
    Solver engine;
    for (auto capacity : {520 * MiB, 2 * GiB}) {
        p.hardware.nvme_total = capacity;
        const double expected = engine.solve(p).objective_us;
        CHECK(expected > 0);
        const auto count = test::allocations;
        for (int i = 0; i < 20; ++i) {
            const auto& plan = engine.solve(p);
            CHECK(plan.objective_us == expected);
            test::verify(p, plan);
        }
        CHECK(test::allocations == count);
    }
}
