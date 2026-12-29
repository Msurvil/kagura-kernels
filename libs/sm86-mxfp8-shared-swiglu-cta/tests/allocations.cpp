#include "fixture.hpp"

#include <atomic>
#include <cstdlib>
#include <new>
#ifdef _MSC_VER
#include <malloc.h>
#endif

namespace {
std::atomic<std::size_t> allocations{};

void* allocate(std::size_t bytes) {
    ++allocations;
    if (auto* p = std::malloc(bytes ? bytes : 1)) return p;
    throw std::bad_alloc();
}

void* aligned_allocate(std::size_t bytes, std::align_val_t a) {
    ++allocations;
    const auto alignment = static_cast<std::size_t>(a);
    if (!bytes) bytes = 1;
#ifdef _MSC_VER
    void* p = _aligned_malloc(bytes, alignment);
#else
    if (bytes > std::numeric_limits<std::size_t>::max() - (alignment - 1))
        throw std::bad_alloc();
    void* p = std::aligned_alloc(alignment, (bytes + alignment - 1) / alignment * alignment);
#endif
    if (p) return p;
    throw std::bad_alloc();
}

void aligned_release(void* p) noexcept {
#ifdef _MSC_VER
    _aligned_free(p);
#else
    std::free(p);
#endif
}
} // namespace

void* operator new(std::size_t n) { return allocate(n); }
void* operator new[](std::size_t n) { return allocate(n); }
void* operator new(std::size_t n, std::align_val_t a) { return aligned_allocate(n, a); }
void* operator new[](std::size_t n, std::align_val_t a) { return aligned_allocate(n, a); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { aligned_release(p); }
void operator delete[](void* p, std::align_val_t) noexcept { aligned_release(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { aligned_release(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { aligned_release(p); }

int main() {
    using namespace mxfp8;
    sample::Fixture data;
    data.randomize();
    const auto before = allocations.load();
    if (!before) return 2; // Control: the fixture must have hit our replacements.
    for (const int m : {1, max_tokens}) {
        const auto p = data.problem(m);
        const auto workspace = std::span{data.scratch}.first(workspace_floats(m));
        if (!reference(p) || !fused(p) || !two_pass(p, workspace)) return 1;
    }
    const auto count = allocations.load() - before;
    std::printf("CPU new/new[] calls during inference: %zu\n", count);
    return count == 0 ? 0 : 1;
}
