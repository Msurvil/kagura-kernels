#include "check.hpp"

#include <limits>
#include <memory>
#include <new>

namespace {
std::size_t allocations = 0;
}

void* operator new(std::size_t size) {
    ++allocations;
    if (void* ptr = std::malloc(size == 0 ? 1 : size)) {
        return ptr;
    }
    throw std::bad_alloc{};
}

void* operator new[](std::size_t size) { return ::operator new(size); }
void operator delete(void* ptr) noexcept { std::free(ptr); }
void operator delete[](void* ptr) noexcept { ::operator delete(ptr); }
void operator delete(void* ptr, std::size_t) noexcept { ::operator delete(ptr); }
void operator delete[](void* ptr, std::size_t) noexcept { ::operator delete(ptr); }

void* operator new(std::size_t size, std::align_val_t alignment) {
    const auto align = static_cast<std::size_t>(alignment);
    if (size > std::numeric_limits<std::size_t>::max() - align - sizeof(void*)) {
        throw std::bad_alloc{};
    }
    std::size_t space = size + align;
    void* base = ::operator new(space + sizeof(void*));
    void* ptr = static_cast<char*>(base) + sizeof(void*);
    std::align(align, size, ptr, space);
    static_cast<void**>(ptr)[-1] = base;
    return ptr;
}

void* operator new[](std::size_t size, std::align_val_t align) {
    return ::operator new(size, align);
}
void operator delete(void* ptr, std::align_val_t) noexcept {
    if (ptr) {
        ::operator delete(static_cast<void**>(ptr)[-1]);
    }
}
void operator delete[](void* ptr, std::align_val_t a) noexcept { ::operator delete(ptr, a); }
void operator delete(void* ptr, std::size_t, std::align_val_t a) noexcept {
    ::operator delete(ptr, a);
}
void operator delete[](void* ptr, std::size_t, std::align_val_t a) noexcept {
    ::operator delete(ptr, a);
}

int main() {
    using namespace remat;
    const Id a[]{0}, b[]{0, 1}, c[]{1, 2}, d[]{2, 3};
    const Node nodes[]{{{}, 1}, {a, 3}, {b, 4}, {c, 2}};
    const Backward steps[]{{d}, {c}, {b}};
    Planner planner({nodes, steps});
    Instruction code[16]{};
    Value args[32]{};
    const auto before = allocations;
    CHECK(before > 0);
    for (int run = 0; run < 100; ++run) {
        for (Amount budget = 0; budget <= 10; ++budget) {
            CHECK(planner.select(budget, run % 2 == 0 ? 16 : 0).feasible);
            CHECK(planner.emit(code, args).written);
        }
    }
    CHECK(allocations == before);
    return 0;
}
