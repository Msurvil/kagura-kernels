#include "check.hpp"

#include <atomic>
#include <limits>
#include <new>
#ifdef _WIN32
#include <malloc.h>
#endif

namespace test {

std::atomic<std::size_t> allocations{0};

void* allocate(std::size_t size, std::size_t alignment = 0) {
    test::allocations.fetch_add(1, std::memory_order_relaxed);
    if (size == 0) size = 1;
    void* ptr = nullptr;
    if (!alignment) {
        ptr = std::malloc(size);
    } else {
#ifdef _WIN32
        ptr = _aligned_malloc(size, alignment);
#else
        if (size > (std::numeric_limits<std::size_t>::max)() - (alignment - 1))
            throw std::bad_alloc{};
        ptr = std::aligned_alloc(alignment, (size + alignment - 1) & ~(alignment - 1));
#endif
    }
    if (!ptr) throw std::bad_alloc{};
    return ptr;
}

void free_aligned(void* ptr) noexcept {
#ifdef _WIN32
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
    using namespace symshape;
    const auto initial = test::allocations.load();
    ::operator delete(::operator new(1));
    CHECK(test::allocations.load() == initial + 1);
    const auto before = test::allocations.load();
    for (Int i = 1; i <= 10000; ++i) {
        const Bindings values{i, i + 1, 8};
        const Dim input[]{B, (4 * S - 2) / 2, 1, H};
        const Dim weights[]{1, B, 8};
        const auto shape = symshape::resolve(input, values);
        CHECK(shape && shape.value.extents()[1] == 2 * i + 1);
        const auto plan = symshape::broadcast(input, weights);
        CHECK(plan && plan.value.axes().back().guarded());
        const auto output = plan.value.resolve(values);
        CHECK(test::matches(output, {i, 2 * i + 1, i, 8}));
        CHECK(output.value.elements());
        CHECK(test::failed(plan.value.resolve({i, i, 2}), Error::incompatible, 3));
    }
    CHECK(test::allocations.load() == before);
    return 0;
}
