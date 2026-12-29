#include "test_common.hpp"

#include <limits>
#include <new>

namespace test {

std::size_t allocations = 0;

void* allocate(std::size_t size) {
    ++allocations;
    if (auto* p = std::malloc(size ? size : 1)) return p;
    throw std::bad_alloc();
}

void* aligned(std::size_t size, std::size_t alignment) {
    alignment = std::max(alignment, alignof(void*));
    if (size > std::numeric_limits<std::size_t>::max() - alignment - sizeof(void*))
        throw std::bad_alloc();
    auto space = size + alignment;
    auto* base = test::allocate(space + sizeof(void*));
    void* start = static_cast<std::byte*>(base) + sizeof(void*);
    auto* result = std::align(alignment, size, start, space);
    static_cast<void**>(result)[-1] = base;
    return result;
}

void free_aligned(void* p) noexcept {
    if (p) std::free(static_cast<void**>(p)[-1]);
}

} // namespace test

void* operator new(std::size_t n) { return test::allocate(n); }
void* operator new[](std::size_t n) { return test::allocate(n); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void* operator new(std::size_t n, std::align_val_t a) {
    return test::aligned(n, static_cast<std::size_t>(a));
}
void* operator new[](std::size_t n, std::align_val_t a) {
    return test::aligned(n, static_cast<std::size_t>(a));
}
void operator delete(void* p, std::align_val_t) noexcept { test::free_aligned(p); }
void operator delete[](void* p, std::align_val_t) noexcept { test::free_aligned(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { test::free_aligned(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { test::free_aligned(p); }

int main() {
    using namespace prefill;
    test::TempSlab temp;
    RadixPrefixCache cache({2, 16, temp.path});
    const test::Key a{1, 2, 3, 4, 5}, b{1, 2, 3, 8, 9}, miss{1, 2, 3, 8, 10};
    cache.insert(a);
    cache.insert(b);
    RestorePlan plan;
    plan.disk_read_extents.reserve(b.size());
    const auto before = test::allocations;
    for (int i = 0; i < 10000; ++i) {
        CHECK(cache.match(a) == Match{2, 3, 0});
        cache.match_and_plan_restore(miss, plan);
        CHECK(plan.disk_read_extents.size() == 2);
        CHECK(plan.hits() == 4);
        CHECK(cache.insert(b) == 5);
        auto pin = cache.pin(a);
        CHECK(pin.size() == 5);
    }
    CHECK(test::allocations == before);
    CHECK(cache.check_invariants());
}
