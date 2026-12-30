#include "check.hpp"

#include <limits>
#include <new>
#ifdef _WIN32
#include <malloc.h>
#endif

namespace {
std::size_t allocations = 0;
}

void* operator new(std::size_t n) {
    ++allocations;
    if (auto* p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}

void* operator new[](std::size_t n) { return ::operator new(n); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }

void* operator new(std::size_t n, std::align_val_t alignment) {
    ++allocations;
    const auto a = static_cast<std::size_t>(alignment);
    if (n == 0) n = 1;
#ifdef _WIN32
    if (auto* p = _aligned_malloc(n, a)) return p;
#else
    if (n > std::numeric_limits<std::size_t>::max() - (a - 1)) throw std::bad_alloc();
    if (auto* p = std::aligned_alloc(a, (n + a - 1) / a * a)) return p;
#endif
    throw std::bad_alloc();
}

void* operator new[](std::size_t n, std::align_val_t a) { return ::operator new(n, a); }
void operator delete(void* p, std::align_val_t) noexcept {
#ifdef _WIN32
    _aligned_free(p);
#else
    std::free(p);
#endif
}
void operator delete[](void* p, std::align_val_t a) noexcept { ::operator delete(p, a); }
void operator delete(void* p, std::size_t, std::align_val_t a) noexcept { ::operator delete(p, a); }
void operator delete[](void* p, std::size_t, std::align_val_t a) noexcept { ::operator delete(p, a); }

int main() {
    ir::Graph g;
    ir::Workspace work;
    std::string text;
    const auto before = allocations;
    g.reserve(1024, 2);
    work.reserve(1024);
    text.reserve(65536);
    CHECK(allocations > before);
    const auto baseline = allocations;
    for (int pass = 0; pass < 5; ++pass) {
        g.clear();
        const auto x = g.input({ir::DType::f32, {4, 4}});
        auto v = g.matmul(x, x);
        for (int i = 0; i < 340; ++i) {
            v = g.relu(g.mul(g.add(v, x), x));
        }
        g.output(v);
        g.output(g.cast(g.reshape(v, {16}), ir::DType::f16));
        ir::verify(g.view());
        CHECK(work.topological_sort(g.view()).size() == 1024);
        work.serialize(g.view(), text);
        CHECK(text.ends_with("return(%1021,%1023)\n"));
        CHECK(allocations == baseline);
    }
    return 0;
}
